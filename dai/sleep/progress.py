
from datetime import datetime

from dai.config import SLEEP_SCORES_FILE
from dai.utils import append_jsonl, load_jsonl


def save_sleep_score(entry: dict):
    append_jsonl(SLEEP_SCORES_FILE, entry)


def load_sleep_scores() -> list[dict]:
    return load_jsonl(SLEEP_SCORES_FILE)


def next_cycle_number() -> int:
    scores = load_sleep_scores()
    if not scores:
        return 1
    return max(s.get("cycle", 0) for s in scores) + 1


def format_progress() -> str:
    scores = load_sleep_scores()
    if not scores:
        return "No sleep history yet. Run a sleep cycle first."

    lines = ["Sleep History:"]
    for s in scores:
        cycle = s.get("cycle", "?")
        date = s.get("date", "?")
        n_q = s.get("n_questions", 0)
        pre = s.get("pre_score", 0)
        post = s.get("post_score", 0)
        pre_n = round(pre * n_q) if n_q else 0
        post_n = round(post * n_q) if n_q else 0
        delta = post_n - pre_n
        sign = "+" if delta >= 0 else ""
        try:
            dt = datetime.strptime(date, "%Y-%m-%d")
            date_str = dt.strftime("%b %d")
        except (ValueError, TypeError):
            date_str = str(date)
        lines.append(f"

    first = scores[0]
    last = scores[-1]
    first_pct = round(first.get("pre_score", 0) * 100)
    last_pct = round(last.get("post_score", 0) * 100)
    n_cycles = len(scores)
    lines.append("")
    lines.append(f"Overall: {first_pct}% -> {last_pct}% recall over {n_cycles} cycle{'s' if n_cycles != 1 else ''}")

    return "\n".join(lines)
