from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

OWNER_TZ = ZoneInfo("Europe/Berlin")
# The customers' time, and the bot's: fixed UTC+3.
MOSCOW = timezone(timedelta(hours=3), "MSK")


def week_key(moment: datetime) -> str:
    """ISO week of the owner's local date of `moment`, e.g. 2026-W45."""
    year, week, _ = moment.astimezone(OWNER_TZ).isocalendar()
    return f"{year}-W{week:02d}"


def day_key(moment: datetime) -> str:
    """The owner's local date of `moment`, e.g. 2026-11-08."""
    return moment.astimezone(OWNER_TZ).date().isoformat()


def local_midnight(moment: datetime, days: int = 0) -> datetime:
    """The owner's local midnight `days` days from the date of `moment`, in that zone."""
    day = moment.astimezone(OWNER_TZ).date() + timedelta(days=days)
    return datetime.combine(day, time.min, tzinfo=OWNER_TZ)
