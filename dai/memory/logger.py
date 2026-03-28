
from datetime import datetime
from pathlib import Path

import dai.config as config
from dai.memory.schema import format_daily_header, format_exchange, format_thought, format_daydream


def _ensure_daily_file() -> tuple[datetime, Path]:
    config.DAILY_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now()
    filename = today.strftime("%Y-%m-%d") + ".md"
    filepath = config.DAILY_DIR / filename
    if not filepath.exists():
        filepath.write_text(format_daily_header(today))
    return today, filepath


def log_exchange(user_msg: str, assistant_msg: str):
    today, filepath = _ensure_daily_file()
    with open(filepath, "a") as f:
        f.write(format_exchange(user_msg, assistant_msg, today))


def log_thought(content: str):
    today, filepath = _ensure_daily_file()
    with open(filepath, "a") as f:
        f.write(format_thought(content, today))


def log_daydream(content: str):
    today, filepath = _ensure_daily_file()
    with open(filepath, "a") as f:
        f.write(format_daydream(content, today))
