
import json
import re
from datetime import datetime
from pathlib import Path


def is_identity_poisoned(text: str) -> bool:
    lower = text.lower()
    if "i'm qwen" in lower or "i am qwen" in lower or "my name is qwen" in lower:
        return True
    if "alibaba" in lower:
        return True
    if "i'm ai" in lower or "i am ai" in lower or "i'm an ai" in lower or "i am an ai" in lower:
        return True
    if "as an ai" in lower:
        return True
    if "i don't have a name" in lower or "i don't have a preferred name" in lower:
        return True
    if "call me anything" in lower or "call me whatever" in lower:
        return True
    return False


def clean_tool_markers(text: str) -> str:
    cleaned = re.sub(r'<tool_call>.*?</tool_call>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'<tool_call>.*', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'\[TOOL_CALL\].*?\[/TOOL_CALL\]', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'\[TOOL_CALL\].*', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    return cleaned.strip()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    examples = []
    for line in path.read_text().strip().split("\n"):
        if line.strip():
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return examples


def write_jsonl(path: Path, items: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")


def append_jsonl(path: Path, item: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(item) + "\n")


def model_path() -> str:
    from dai.config import MODEL_DIR, MODEL_REPO
    if (MODEL_DIR / "config.json").exists():
        return str(MODEL_DIR)
    return MODEL_REPO


def daily_path(date: datetime | None = None) -> Path:
    from dai.config import DAILY_DIR
    d = date or datetime.now()
    return DAILY_DIR / f"{d.strftime('%Y-%m-%d')}.md"


THOUGHT_RE = re.compile(r"\*Thought:\s*(.+?)\*", re.DOTALL)


def ts() -> str:
    return datetime.now().strftime("%H:%M:%S")
