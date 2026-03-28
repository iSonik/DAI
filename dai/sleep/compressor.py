
import re
from datetime import datetime, timedelta
from pathlib import Path

from dai.config import DAILY_DIR, DAILY_KEEP_DAYS, MONTHLY_DIR, WEEKLY_DIR, WEEKLY_KEEP_DAYS
from dai.memory.schema import format_monthly_summary, format_weekly_summary


def compress(engine, logger):
    logger("Starting compression phase...")
    _compress_daily_to_weekly(engine, logger)
    _compress_weekly_to_monthly(engine, logger)
    logger("Compression complete.")


def _compress_daily_to_weekly(engine, logger):
    if not DAILY_DIR.exists():
        return

    cutoff = datetime.now() - timedelta(days=DAILY_KEEP_DAYS)
    old_files: list[tuple[datetime, Path]] = []

    for md_file in DAILY_DIR.glob("*.md"):
        try:
            file_date = datetime.strptime(md_file.stem, "%Y-%m-%d")
            if file_date < cutoff:
                old_files.append((file_date, md_file))
        except ValueError:
            continue

    if not old_files:
        logger("No daily files old enough to compress.")
        return

    old_files.sort(key=lambda x: x[0])

    weeks: dict[str, list[tuple[datetime, Path]]] = {}
    for date, path in old_files:
        week_key = date.strftime("%Y-W%W")
        weeks.setdefault(week_key, []).append((date, path))

    WEEKLY_DIR.mkdir(parents=True, exist_ok=True)

    for week_key, files in weeks.items():
        week_file = WEEKLY_DIR / f"{week_key}.md"
        if week_file.exists():
            for _, path in files:
                path.unlink()
            continue

        combined = ""
        dates = []
        for date, path in sorted(files, key=lambda x: x[0]):
            combined += path.read_text() + "\n\n"
            dates.append(date)

        summary = _summarize(engine, combined, "week")

        week_start = min(dates).strftime("%Y-%m-%d")
        week_end = max(dates).strftime("%Y-%m-%d")
        week_file.write_text(format_weekly_summary(week_start, week_end, summary))

        logger(f"Compressed {len(files)} daily files into {week_file.name}")

        for _, path in files:
            path.unlink()


def _compress_weekly_to_monthly(engine, logger):
    if not WEEKLY_DIR.exists():
        return

    cutoff = datetime.now() - timedelta(days=WEEKLY_KEEP_DAYS)
    old_files: list[tuple[str, Path]] = []

    for md_file in WEEKLY_DIR.glob("*.md"):
        try:
            match = re.match(r"(\d{4})-W(\d{2})", md_file.stem)
            if match:
                year, week = int(match.group(1)), int(match.group(2))

                file_date = datetime.strptime(f"{year}-W{week:02d}-1", "%Y-W%W-%w")
                if file_date < cutoff:
                    month_key = file_date.strftime("%Y-%m")
                    old_files.append((month_key, md_file))
        except ValueError:
            continue

    if not old_files:
        return

    months: dict[str, list[Path]] = {}
    for month_key, path in old_files:
        months.setdefault(month_key, []).append(path)

    MONTHLY_DIR.mkdir(parents=True, exist_ok=True)

    for month_key, files in months.items():
        month_file = MONTHLY_DIR / f"{month_key}.md"
        if month_file.exists():
            for path in files:
                path.unlink()
            continue

        combined = ""
        for path in sorted(files):
            combined += path.read_text() + "\n\n"

        summary = _summarize(engine, combined, "month")

        month_name = datetime.strptime(month_key, "%Y-%m").strftime("%B %Y")
        month_file.write_text(format_monthly_summary(month_name, summary))

        logger(f"Compressed {len(files)} weekly files into {month_file.name}")

        for path in files:
            path.unlink()


def _summarize(engine, text: str, period: str) -> str:
    max_input = 4000
    if len(text) > max_input:
        text = text[:max_input] + "\n\n[...truncated...]"

    instruction = (
        f"Summarize the following {period} of conversations into a concise summary. "
        "Focus on:\n"
        "- Key facts learned about the user\n"
        "- Important topics discussed\n"
        "- Preferences or corrections mentioned\n"
        "- Any patterns in the user's interests\n\n"
        "Be concise but preserve all important personal details."
    )
    messages = [
        {"role": "user", "content": f"{instruction}\n\n{text}"},
    ]

    return engine.generate(messages, max_tokens=500)
