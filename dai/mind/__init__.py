
import random
from datetime import datetime, timedelta

import dai.config as config


def _has_week_sources() -> bool:
    if not config.DAILY_DIR.exists():
        return False
    today = datetime.now().date()
    for i in range(1, 8):
        d = today - timedelta(days=i)
        if (config.DAILY_DIR / f"{d.isoformat()}.md").exists():
            return True
    return False


def _has_month_sources() -> bool:
    for d in [config.WEEKLY_DIR, config.MONTHLY_DIR]:
        if d.exists() and any(d.glob("*.md")):
            return True
    return False


def pick_mind_scope() -> str:
    weights = [config.MIND_SCOPE_TODAY, config.MIND_SCOPE_WEEK, config.MIND_SCOPE_MONTH]
    choice = random.choices(["today", "week", "month"], weights=weights, k=1)[0]

    if choice == "month":
        if _has_month_sources():
            return "month"
        if _has_week_sources():
            return "week"
        return "today"

    if choice == "week":
        if _has_week_sources():
            return "week"
        return "today"

    return "today"
