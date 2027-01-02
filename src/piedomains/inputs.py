"""Checks on arguments at the public boundary.

Each raises instead of guessing: a string where a list belongs, a count below one,
or a date in the wrong shape would otherwise run and return plausible rows.
"""

import re
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def input_list(inputs: Iterable[str]) -> list[str]:
    """Return the inputs as a list, refusing a bare string.

    Args:
        inputs: Domains or URLs.

    Returns:
        list[str]: The inputs, in order.

    Raises:
        TypeError: If ``inputs`` is a single string, which iterates as characters.
    """
    if isinstance(inputs, str | bytes):
        raise TypeError(
            f"expected a list of domains or URLs, got the string {inputs!r}; "
            f"wrap it in a list: [{inputs!r}]"
        )
    return list(inputs)


def positive_count(name: str, value: int | None, default: int | None = None) -> int:
    """Return ``value``, or ``default`` when it is ``None``, refusing counts below 1.

    Args:
        name: Argument name, for the error message.
        value: The count given.
        default: Used when ``value`` is ``None``.

    Returns:
        int: The count.

    Raises:
        ValueError: If the count is not an integer of at least 1.
    """
    count = default if value is None else value
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{name} must be an integer of at least 1, got {count!r}")
    return count


def archive_date(value: str | datetime | None) -> str | None:
    """Validate an archive.org date.

    Args:
        value: ``YYYYMMDD`` string, ``datetime``, or ``None``.

    Returns:
        str | None: The date as ``YYYYMMDD``, or ``None``.

    Raises:
        ValueError: If the date is malformed, not a real date, or outside
            2000-01-01 to today.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        value = value.strftime("%Y%m%d")
    # strptime alone is lenient: it reads "202411" as 2024-01-01.
    if not isinstance(value, str) or not re.fullmatch(r"\d{8}", value):
        raise ValueError(f"archive_date must be in YYYYMMDD format, got {value!r}")
    try:
        parsed = datetime.strptime(value, "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"archive_date {value!r} is not a valid date") from exc
    # "Today" is the later of the local and UTC dates: the archive fallback dates
    # its lookups in UTC, which is already tomorrow in the evening west of UTC.
    today = max(datetime.now().date(), datetime.now(UTC).date())
    if not date(2000, 1, 1) <= parsed.date() <= today:
        raise ValueError("archive_date must be between 20000101 and today's date")
    return value
