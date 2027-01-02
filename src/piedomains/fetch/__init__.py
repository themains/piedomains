"""Getting a page: live, from archive.org, or from Common Crawl, safely."""

from typing import TYPE_CHECKING

from .archive import ArchiveFetcher
from .base import BaseFetcher, FetchResult
from .live import PlaywrightFetcher

if TYPE_CHECKING:
    from datetime import datetime

__all__ = [
    "ArchiveFetcher",
    "BaseFetcher",
    "FetchResult",
    "PlaywrightFetcher",
    "get_fetcher",
]


def get_fetcher(
    archive_date: str | datetime | None = None, max_parallel: int | None = None
) -> BaseFetcher:
    """Factory function to get appropriate fetcher.

    Args:
        archive_date: If provided, returns ArchiveFetcher for this date.
                     If None, returns PlaywrightFetcher for current content.
        max_parallel: Concurrent fetches. ``None`` uses the fetcher's own setting,
            ``max_parallel`` live or ``archive_max_parallel`` for archive.org.

    Returns:
        BaseFetcher: Appropriate fetcher instance
    """
    if archive_date is not None:
        return ArchiveFetcher(archive_date, max_parallel)
    else:
        return PlaywrightFetcher(max_parallel)
