
from datetime import datetime

from dai.config import ASSISTANT_NAME


def format_exchange(user_msg: str, assistant_msg: str, timestamp: datetime | None = None) -> str:
    ts = timestamp or datetime.now()
    time_str = ts.strftime("%H:%M")
    return (
        f"### {time_str}\n"
        f"**You:** {user_msg}\n\n"
        f"**{ASSISTANT_NAME}:** {assistant_msg}\n\n"
        f"---\n\n"
    )


def format_daily_header(date: datetime | None = None) -> str:
    d = date or datetime.now()
    return f"# {d.strftime('%A, %B %d, %Y')}\n\n"


def format_weekly_summary(week_start: str, week_end: str, summary: str) -> str:
    return (
        f"# Week: {week_start} to {week_end}\n\n"
        f"{summary}\n\n"
    )


def format_monthly_summary(month: str, summary: str) -> str:
    return (
        f"# {month}\n\n"
        f"{summary}\n\n"
    )


def format_thought(content: str, timestamp: datetime | None = None) -> str:
    ts = timestamp or datetime.now()
    time_str = ts.strftime("%H:%M")
    return f"### {time_str}\n*Thought: {content}*\n\n---\n\n"


def format_daydream(content: str, timestamp: datetime | None = None) -> str:
    ts = timestamp or datetime.now()
    time_str = ts.strftime("%H:%M")
    return f"### {time_str}\n*Daydream: {content}*\n\n---\n\n"
