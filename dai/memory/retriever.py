
import re
import sqlite3
import struct
from datetime import datetime, timedelta

import dai.config as config

_embedder = None
_file_mtimes: dict[str, float] = {}
_db: sqlite3.Connection | None = None
_USER_WEIGHT = 5.0
_ASSISTANT_WEIGHT = 1.0


def set_embedder(embedder):
    global _embedder
    _embedder = embedder


def get_random_chunks(n: int = 2, scope: str | None = None) -> list[str]:
    db = _get_index()
    where, params = _scope_filter(scope)
    sql = (
        f"SELECT full_content FROM exchange_vecs {where}"
        "ORDER BY weight * ABS(RANDOM() % 1000) DESC LIMIT ?"
    )
    params.append(n)
    rows = db.execute(sql, params).fetchall()
    return [row[0] for row in rows]


def _scope_filter(scope: str | None) -> tuple[str, list]:
    if scope is None:
        return ("", [])

    today = datetime.now().date()

    if scope == "today":
        return ("WHERE source = ? ", [today.isoformat()])

    if scope == "week":
        week_dates = [(today - timedelta(days=i)).isoformat() for i in range(1, 8)]
        placeholders = ", ".join("?" for _ in week_dates)
        return (f"WHERE source IN ({placeholders}) ", week_dates)

    if scope == "month":
        excluded = [today.isoformat()]
        excluded += [(today - timedelta(days=i)).isoformat() for i in range(1, 8)]
        excluded.append("identity")
        placeholders = ", ".join("?" for _ in excluded)
        return (f"WHERE source NOT IN ({placeholders}) ", excluded)

    return ("", [])


def search_memory(query: str, max_results: int = 10) -> str:
    query = query.strip()
    if not query:
        return "No relevant memories found."

    db = _get_index()

    if _embedder is not None:
        results = _hybrid_search(db, query, max_results)
    else:
        results = _bm25_search(db, query, max_results)

    if not results:
        return "No relevant memories found."

    parts = []
    for source, content in results:
        parts.append(f"[{source}]\n{content.strip()}")
    return "\n\n".join(parts)


def _get_index() -> sqlite3.Connection:
    global _db, _file_mtimes

    current_mtimes = _scan_mtimes()
    if _db is not None and current_mtimes == _file_mtimes:
        return _db

    _db = _build_index()
    _file_mtimes = current_mtimes
    return _db


def _scan_mtimes() -> dict[str, float]:
    mtimes = {}
    for directory in [config.DAILY_DIR, config.WEEKLY_DIR, config.MONTHLY_DIR]:
        if not directory.exists():
            continue
        for path in directory.glob("*.md"):
            mtimes[str(path)] = path.stat().st_mtime
    if config.IDENTITY_FILE.exists():
        mtimes[str(config.IDENTITY_FILE)] = config.IDENTITY_FILE.stat().st_mtime
    return mtimes


def _build_index() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")

    db.execute(
        "CREATE VIRTUAL TABLE exchanges USING fts5("
        "  source UNINDEXED, user_text, assistant_text, full_content UNINDEXED,"
        "  tokenize='unicode61'"
        ")"
    )

    db.execute(
        "CREATE TABLE exchange_vecs ("
        "  id INTEGER PRIMARY KEY,"
        "  source TEXT,"
        "  full_content TEXT,"
        "  embedding BLOB,"
        "  weight REAL DEFAULT 1.0"
        ")"
    )

    exchanges: list[tuple[str, str, str, str]] = []

    for directory in [config.DAILY_DIR, config.WEEKLY_DIR, config.MONTHLY_DIR]:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.md")):
            text = path.read_text()

            if "daily" in str(path.parent):
                blocks = re.split(r"^---$", text, flags=re.MULTILINE)
                for block in blocks:
                    block = block.strip()
                    if not block or block.startswith("# "):
                        continue
                    if "*Thought:" in block or "*Daydream:" in block:
                        content = re.sub(r"###.*\n", "", block).strip()
                        exchanges.append((path.stem, content, "", block))
                    else:
                        user_text, assistant_text = _split_exchange(block)
                        exchanges.append((path.stem, user_text, assistant_text, block))
            else:
                exchanges.append((path.stem, text, "", text))

    if config.IDENTITY_FILE.exists():
        text = config.IDENTITY_FILE.read_text()
        exchanges.append(("identity", text, "", text))

    for source, user_text, assistant_text, full_content in exchanges:
        db.execute(
            "INSERT INTO exchanges (source, user_text, assistant_text, full_content)"
            " VALUES (?, ?, ?, ?)",
            (source, user_text, assistant_text, full_content),
        )

    if exchanges:
        vectors = None
        if _embedder is not None:
            texts = [full for _, _, _, full in exchanges]
            vectors = _embedder.embed(texts)

        for i, (source, _, _, full_content) in enumerate(exchanges):
            blob = _vec_to_blob(vectors[i]) if vectors is not None else None
            weight = _compute_weight(full_content)
            db.execute(
                "INSERT INTO exchange_vecs (id, source, full_content, embedding, weight)"
                " VALUES (?, ?, ?, ?, ?)",
                (i + 1, source, full_content, blob, weight),
            )

    db.commit()
    return db


def _hybrid_search(
    db: sqlite3.Connection, query: str, max_results: int
) -> list[tuple[str, str]]:
    vector_results = _vector_search(db, query, max_results=20)
    bm25_results = _bm25_search_scored(db, query, max_results=20)

    vector_scores = _normalize_scores(vector_results)
    bm25_scores = _normalize_scores(bm25_results)

    all_ids = set(vector_scores.keys()) | set(bm25_scores.keys())

    merged = []
    for rid in all_ids:
        vs = vector_scores.get(rid, 0.0)
        bs = bm25_scores.get(rid, 0.0)
        combined = config.VECTOR_WEIGHT * vs + config.BM25_WEIGHT * bs
        merged.append((rid, combined))

    merged.sort(key=lambda x: x[1], reverse=True)

    results = []
    for rid, _score in merged[:max_results]:
        row = db.execute(
            "SELECT source, full_content FROM exchange_vecs WHERE id = ?", (rid,)
        ).fetchone()
        if row:
            results.append((row[0], row[1]))
    return results


def _vector_search(
    db: sqlite3.Connection, query: str, max_results: int = 20
) -> list[tuple[int, float]]:
    if _embedder is None:
        return []

    query_vec = _embedder.embed([query])[0]

    rows = db.execute("SELECT id, embedding FROM exchange_vecs").fetchall()
    if not rows:
        return []

    scored = []
    for row_id, blob in rows:
        stored_vec = _blob_to_vec(blob)
        sim = _cosine_similarity(query_vec, stored_vec)
        scored.append((row_id, sim))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:max_results]


def _bm25_search_scored(
    db: sqlite3.Connection, query: str, max_results: int = 20
) -> list[tuple[int, float]]:
    rows = _fts_match(
        db, query,
        f"SELECT rowid, -bm25(exchanges, {_USER_WEIGHT}, {_ASSISTANT_WEIGHT}) AS score",
        "ORDER BY score DESC",
        max_results,
    )
    return [(row[0], row[1]) for row in rows]


def _bm25_search(
    db: sqlite3.Connection, query: str, max_results: int
) -> list[tuple[str, str]]:
    rows = _fts_match(
        db, query,
        f"SELECT source, full_content, bm25(exchanges, {_USER_WEIGHT}, {_ASSISTANT_WEIGHT}) AS rank",
        "ORDER BY rank",
        max_results,
    )
    return [(row[0], row[1]) for row in rows]


def _fts_match(
    db: sqlite3.Connection, query: str, select: str, order: str, max_results: int
) -> list[tuple]:
    fts_query = _build_fts_query(query)
    if not fts_query:
        return []

    sql = f"{select} FROM exchanges WHERE exchanges MATCH ? {order} LIMIT ?"

    try:
        return db.execute(sql, (fts_query, max_results)).fetchall()
    except sqlite3.OperationalError:
        terms = re.findall(r"[a-z0-9]+", query.lower())
        if not terms:
            return []
        fallback = " OR ".join(f'"{t}"' for t in terms)
        try:
            return db.execute(sql, (fallback, max_results)).fetchall()
        except sqlite3.OperationalError:
            return []


def _compute_weight(content: str) -> float:
    lower = content.lower()
    if any(w in lower for w in [
        "no,", "no!", "wrong", "actually,", "actually it",
        "i told you", "i said", "that's not", "thats not",
        "not ", "correct ",
    ]):
        return 3.0
    if any(w in lower for w in [
        "my favorite", "i like", "i love", "i hate",
        "my name", "i prefer", "i always", "i never",
    ]):
        return 2.5
    if any(w in lower for w in [
        "!", "haha", "lol", "wow", "damn", "awesome",
        "annoying", "frustrat", "happy", "sad", "angry",
    ]):
        return 2.0
    if "*thought:" in lower or "*daydream:" in lower:
        return 1.5
    return 1.0


def _split_exchange(block: str) -> tuple[str, str]:
    user_parts = []
    assistant_parts = []

    parts = re.split(r"\*\*(You|Assistant|Dai):\*\*", block)
    i = 1
    while i < len(parts) - 1:
        speaker = parts[i]
        text = parts[i + 1].strip()
        if speaker == "You":
            user_parts.append(text)
        elif speaker in ("Assistant", "Dai"):
            assistant_parts.append(text)
        i += 2

    return " ".join(user_parts), " ".join(assistant_parts)


def _build_fts_query(query: str) -> str | None:
    tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 1]
    if not tokens:
        return None
    return " OR ".join(f'"{t}"' for t in tokens)


def _normalize_scores(results: list[tuple[int, float]]) -> dict[int, float]:
    if not results:
        return {}
    scores = [s for _, s in results]
    min_s = min(scores)
    max_s = max(scores)
    spread = max_s - min_s
    if spread == 0:
        return {rid: 1.0 for rid, _ in results}
    return {rid: (s - min_s) / spread for rid, s in results}


def _vec_to_blob(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _blob_to_vec(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"{n}f", blob))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
