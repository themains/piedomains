#!/usr/bin/env python3
"""Data collector for piedomains - separates data collection from inference.

This module provides clean separation between data fetching and classification,
enabling reusability, transparency, and reproducibility.
"""

import hashlib
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock

from .config import get_config
from .fetch import FetchResult, get_fetcher
from .inputs import archive_date as valid_archive_date
from .inputs import input_list, positive_count
from .logs import get_logger
from .outcomes import commoncrawl_counts
from .urls import domain_of, page_url, without_userinfo

_SAFE_STEM = re.compile(r"[a-z0-9_\[][a-z0-9.\-_:\[\]]*")
_MAX_STEM = 240
logger = get_logger()


# What a fetch record keeps: everything about the fetch, nothing about the input.
_RECORD_FIELDS = (
    "text_path",
    "image_path",
    "source",
    "snapshot_timestamp",
    "date_time_collected",
    "fetch_success",
    "error",
    "error_code",
    "title",
    "meta_description",
)


def _sha256(path: Path) -> str:
    """Checksum a file.

    Args:
        path: The file.

    Returns:
        str: Its SHA-256, in hex.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_stem(url: str, archive_date: str | None = None) -> str:
    """Build the cache filename stem for an input.

    A page other than the site root gets its own key, made from a hash of its path
    and query: keyed by domain alone, ``example.com/news`` and ``example.com/shop``
    shared one set of files and one prediction. The archive date is part of the
    key too, or a live fetch and a 2010 snapshot overwrite each other.

    Args:
        url: A domain or URL, as the caller gave it.
        archive_date: The archive date the files were collected for, if any.
    archive_date: The archive date the files were collected for, if any.

    Returns:
        str: Filename stem, unique per (page, archive_date).
    """
    stem = domain_of(url)
    page = page_url(url)
    # An input that names no valid host comes back as typed, and may hold path
    # separators (`./foo/bar`): it gets a name that is only a hash.
    if not _SAFE_STEM.fullmatch(stem):
        stem = "invalid_" + hashlib.sha256(url.encode()).hexdigest()[:12]
    # The site root over https keeps the bare stem; any other page gets a hash of
    # its full identity, so pages that differ only by scheme, a trailing slash or
    # a fragment route never share files.
    elif page != f"https://{stem}/":
        stem += "_" + hashlib.sha256(page.encode()).hexdigest()[:12]
    # A host can have 253 characters and a file name 255, suffixes included.
    if len(stem) > _MAX_STEM:
        stem = "long_" + hashlib.sha256(page.encode()).hexdigest()[:24]
    if archive_date:
        stem += f"@{archive_date}"
    return stem


class DataCollector:
    """Pure data collection for domain content analysis.

    Separates data fetching from inference, enabling:
    - Data reuse across multiple models
    - Clear data lineage and inspection
    - Reproducible analysis workflows

    Example:
        >>> collector = DataCollector(cache_dir="cache")
        >>> data = collector.collect(["cnn.com", "bbc.com"])
        >>> # data is now JSON with file paths for downstream inference
    """

    def __init__(
        self,
        cache_dir: str = "cache",
        archive_date: str | None = None,
        max_parallel: int | None = None,
    ):
        """Initialize data collector.

        Args:
            cache_dir: Directory for storing collected data
            archive_date: Date for archive.org snapshots (YYYYMMDD format)
            max_parallel: Pages fetched at once. ``None`` uses the fetcher's setting;
                below 1 raises ``ValueError``, as does a malformed ``archive_date``.
        """
        self.config = get_config()
        self.cache_dir = Path(cache_dir)
        self.archive_date = valid_archive_date(archive_date)

        # Create organized directory structure
        self.html_dir = self.cache_dir / "html"
        self.images_dir = self.cache_dir / "images"
        self.metadata_dir = self.cache_dir / "metadata"
        self.pages_dir = self.cache_dir / "pages"

        for dir_path in [
            self.html_dir,
            self.images_dir,
            self.metadata_dir,
            self.pages_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Initialize fetcher
        # Pass only an explicit value: each fetcher falls back to its own setting, and
        # filling in the live `max_parallel` here overrode `archive_max_parallel`.
        self.fetcher = get_fetcher(
            archive_date=self.archive_date, max_parallel=max_parallel
        )
        self.max_parallel = self.fetcher.max_parallel

        logger.info(f"Initialized DataCollector with cache_dir: {self.cache_dir}")

    def collect(
        self,
        domains: list[str],
        collection_id: str | None = None,
        use_cache: bool = True,
        save_metadata: bool = True,
    ) -> dict:
        """Collect data for domains and return structured metadata.

        Args:
            domains: List of domain names or URLs to collect data for. A single
                string raises ``TypeError``.
            collection_id: Optional identifier for this collection (auto-generated if None)
            use_cache: Whether to use cached data when available
            save_metadata: Whether to save collection metadata to file

        Returns:
            Dictionary with collection metadata and file paths

        Example:
            >>> collector = DataCollector()
            >>> data = collector.collect(["cnn.com", "bbc.com"])
            >>> print(data["domains"][0]["text_path"])
            html/cnn.com.html

        Raises:
            ValueError: If an argument is invalid.
        """
        domains = input_list(domains)
        if not domains:
            raise ValueError("domains list cannot be empty")

        collection_id = collection_id or str(uuid.uuid4())
        self.fetcher.commoncrawl = None
        collection_start = datetime.now(UTC)

        logger.info(f"Starting data collection for {len(domains)} domains")

        # One fetch per page per call, however many inputs name it ("a.com" and
        # "https://a.com" are one page), then one entry per input, in input order.
        by_page: dict[str, dict] = {}
        for domain in domains:
            page = page_url(domain)
            if page not in by_page:
                by_page[page] = self._collect_single_domain(domain, use_cache)
        collected_domains = [{**by_page[page_url(d)], "url": d} for d in domains]

        # Create collection metadata
        metadata = {
            "collection_id": collection_id,
            "timestamp": collection_start.isoformat(),
            "config": {
                # Absolute: the paths below are relative to it, and a collection may be
                # replayed from another working directory.
                "cache_dir": str(self.cache_dir.resolve()),
                "archive_date": self.archive_date,
                "fetcher_type": "archive" if self.archive_date else "live",
                "max_parallel": self.max_parallel,
            },
            "domains": collected_domains,
            "summary": {
                "total_domains": len(domains),
                "commoncrawl": commoncrawl_counts(collected_domains),
                "successful": len([d for d in collected_domains if d["fetch_success"]]),
                "failed": len([d for d in collected_domains if not d["fetch_success"]]),
            },
        }

        # Save metadata if requested
        if save_metadata:
            metadata_file = self.metadata_dir / f"collection_{collection_id}.json"
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Saved collection metadata to {metadata_file}")

        logger.info(f"Data collection complete: {metadata['summary']}")
        return metadata

    def _cache_stem(self, url: str) -> str:
        """Build the cache filename stem for an input; see ``cache_stem``.

        Args:
            url: A domain or URL, as the caller gave it.

        Returns:
            str: Filename stem, unique per (page, archive_date).
        """
        return cache_stem(url, self.archive_date)

    def _paths(self, url: str) -> tuple[Path, Path, Path]:
        """Cache files for an input: HTML, screenshot, and the record of the fetch.

        Args:
            url: A domain or URL, as the caller gave it.

        Returns:
            tuple[Path, Path, Path]: HTML file, screenshot file, fetch record.
        """
        stem = self._cache_stem(url)
        return (
            self.html_dir / f"{stem}.html",
            self.images_dir / f"{stem}.png",
            self.pages_dir / f"{stem}.json",
        )

    def _cached_entry(self, url: str, domain_name: str) -> dict | None:
        """The saved entry for a domain, if its files and fetch record are all present.

        Only a complete fetch is a hit. A page saved without its screenshot, or
        without its text, is fetched again rather than served as permanently
        missing one modality. The exception is a Common Crawl page, which never has a
        screenshot: refetching it would rerun every fallback to get the same text.

        The record keeps what the files alone cannot say: whether the content came
        from the live site or archive.org, the capture used, and when it was
        collected. Without it a cache hit reported archived content as live, timed
        at the moment of the cache read.

        Args:
            url: The caller's input for this domain.
            domain_name: Parsed domain name.

        Returns:
            dict | None: The entry, or ``None`` on a cache miss.
        """
        html_file, image_file, record = self._paths(url)
        if not html_file.exists():
            return None
        try:
            saved = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Missing, unreadable or truncated: a miss, not a crash.
            return None
        text_only = isinstance(saved, dict) and saved.get("source") == "commoncrawl"
        if not (text_only or image_file.exists()):
            return None
        if not self._describes(saved, html_file, image_file):
            return None
        saved = {k: saved[k] for k in _RECORD_FIELDS}
        logger.info(f"Using cached data for {domain_name}")
        # The files whose checksums were compared, whatever paths the record holds.
        if text_only:
            saved["commoncrawl_status"] = "cached"
        saved["text_path"] = str(html_file.relative_to(self.cache_dir))
        saved["image_path"] = (
            None if text_only else str(image_file.relative_to(self.cache_dir))
        )
        return {**saved, "url": url, "domain": domain_name, "cached": True}

    def _describes(self, saved: Any, html_file: Path, image_file: Path) -> bool:
        """Whether a fetch record is complete and is about the files now on disk.

        Two refreshes of one page can overlap and leave one's HTML beside the other's
        screenshot. The checksums say whether both files came from the fetch on record.

        Args:
            saved: The parsed record.
            html_file: The page's cached HTML.
            image_file: The page's cached screenshot.

        Returns:
            bool: False for a partial record, or files from another fetch.
        """
        if not isinstance(saved, dict) or not saved.get("fetch_success"):
            return False
        if not all(k in saved for k in (*_RECORD_FIELDS, "sha256")):
            return False
        if saved["source"] not in ("live", "archive", "commoncrawl"):
            return False
        if not isinstance(saved["date_time_collected"], str):
            return False
        try:
            # A Common Crawl page has no image to read. Every other record must match
            # its image, so a stray file beside a text-only record is no hit.
            text_only = saved["source"] == "commoncrawl"
            image = None if text_only else _sha256(image_file)
            return saved["sha256"] == [_sha256(html_file), image]
        except (OSError, TypeError, IndexError, KeyError):
            return False

    @staticmethod
    def _failure_entry(
        url: str, domain_name: str, error: str, error_code: str | None = None
    ) -> dict:
        """An entry for a domain whose content could not be collected.

        Args:
            url: The caller's input for this domain.
            domain_name: Parsed domain name.
            error: What went wrong.
            error_code: The fetcher's own code for it, when it has one.

        Returns:
            dict: The entry, with every field present.
        """
        return {
            "url": url,
            "domain": domain_name,
            "text_path": None,
            "image_path": None,
            "source": None,
            "snapshot_timestamp": None,
            "date_time_collected": datetime.now(UTC).isoformat(),
            "fetch_success": False,
            "cached": False,
            "error": error,
            # The fetcher's own classification. Without it a detected bot wall
            # arrives as `unknown`.
            "error_code": error_code or None,
            "title": None,
            "meta_description": None,
        }

    def _entry_from_result(
        self,
        url: str,
        domain_name: str,
        result: FetchResult,
        screenshot: Path | None,
        use_cache: bool,
    ) -> dict:
        """Save a fetch result to the cache and describe it.

        Args:
            url: The caller's input for this domain.
            domain_name: Parsed domain name.
            result: What the fetcher returned.
            screenshot: This fetch's own screenshot file, moved into the cache here,
                or ``None`` if none was written.
            use_cache: Whether a copy another caller saved meanwhile will do.

        Returns:
            dict: The entry, with every field present.
        """
        if not result.success:
            logger.warning(
                f"Failed to fetch data for {without_userinfo(url)}: {result.error}"
            )
            entry = self._failure_entry(
                url, domain_name, result.error, result.error_code
            )
            entry["commoncrawl_status"] = result.commoncrawl_status
            return entry

        # One writer at a time, across threads and processes, so the files and the entry
        # returned for them are always one fetch's.
        try:
            with FileLock(self.cache_dir / ".lock"):
                # Someone else fetched this page while we did, and may be reading the
                # files now. Replacing them would put our content under their entry.
                if use_cache and (theirs := self._cached_entry(url, domain_name)):
                    return theirs
                return self._save(url, domain_name, result, screenshot)
        except OSError as e:
            logger.error(f"Could not save {without_userinfo(url)} to the cache: {e}")
            return self._failure_entry(
                url, domain_name, f"could not save to cache: {e}"
            )

    def _save(
        self, url: str, domain_name: str, result: FetchResult, screenshot: Path | None
    ) -> dict:
        """Write a successful fetch's files and record, holding the cache lock.

        Args:
            url: The caller's input for this domain.
            domain_name: Parsed domain name.
            result: What the fetcher returned.
            screenshot: This fetch's own screenshot file, or ``None``.

        Returns:
            dict: The entry, with every field present. A file that cannot be written
            raises ``OSError``.
        """
        html_file, image_file, record = self._paths(url)
        # Checksums of what this fetch produced, taken before the files reach their
        # shared names, where an overlapping refresh can replace them.
        html = result.html.encode("utf-8", errors="replace")
        sums = [
            hashlib.sha256(html).hexdigest(),
            _sha256(screenshot) if screenshot else None,
        ]
        # A refresh that yields less than the cached copy must not leave the old
        # files behind.
        if html:
            html_file.write_bytes(html)
        else:
            html_file.unlink(missing_ok=True)
        if screenshot is None:
            image_file.unlink(missing_ok=True)
        else:
            screenshot.replace(image_file)

        entry = {
            "url": url,
            "domain": domain_name,
            # Advertise each modality only if it was written. A page that renders but
            # yields almost no text succeeds with a screenshot and no HTML.
            "text_path": (
                str(html_file.relative_to(self.cache_dir)) if result.html else None
            ),
            "image_path": (
                str(image_file.relative_to(self.cache_dir)) if screenshot else None
            ),
            # "live", "archive" or "commoncrawl": a bot-walled page recovered from a
            # third party is not the site as it stands today, and the caller has to be
            # able to see that.
            "source": result.source,
            "snapshot_timestamp": result.snapshot_timestamp or None,
            "date_time_collected": datetime.now(UTC).isoformat(),
            "fetch_success": True,
            "cached": False,
            # A fetch can succeed for one modality and not the other. The reason says
            # the text failed because the page rendered 11 words, not that a file
            # went missing.
            "error": result.error or None,
            "error_code": result.error_code or None,
            "commoncrawl_status": result.commoncrawl_status,
            "title": result.title or None,
            "meta_description": result.meta_description or None,
        }
        saved = {k: entry[k] for k in _RECORD_FIELDS} | {"sha256": sums}
        try:
            partial = record.with_name(f"{uuid.uuid4().hex}.partial")
            partial.write_text(json.dumps(saved), encoding="utf-8")
            partial.replace(record)
        except OSError as e:
            # The files are written and the entry is right; only the next cache hit
            # is lost, and it becomes a fetch.
            logger.warning(
                f"Could not save the fetch record for {without_userinfo(url)}: {e}"
            )
        return entry

    def _begin(self, url: str, domain_name: str, use_cache: bool) -> dict | None:
        """Answer a page from the cache, or clear its record for a fetch.

        A refresh that fails, or is interrupted between one file and the next, is then
        a cache miss rather than an old copy served as if the refresh had worked.

        Args:
            url: The caller's input.
            domain_name: Parsed domain name.
            use_cache: Whether a cached copy will do.

        Returns:
            dict | None: The cached entry, a failure entry if the record could not be
            removed, or ``None`` when the page is to be fetched.
        """
        # First without the lock, so a cache that can only be read still answers.
        if use_cache and (cached := self._cached_entry(url, domain_name)):
            return cached
        try:
            with FileLock(self.cache_dir / ".lock"):
                # Again, or a copy saved since the first look would lose its record.
                if use_cache and (cached := self._cached_entry(url, domain_name)):
                    return cached
                self._paths(url)[2].unlink(missing_ok=True)
        except OSError as e:
            logger.error(f"Could not update the cache for {without_userinfo(url)}: {e}")
            return self._failure_entry(
                url, domain_name, f"could not update the cache: {e}"
            )
        return None

    def _collect_single_domain(self, domain: str, use_cache: bool) -> dict:
        """Collect data for a single domain.

        Args:
            domain: Domain name or URL
            use_cache: Whether to use cached data

        Returns:
            Dictionary with domain collection results
        """
        domain_name = domain_of(domain)
        if entry := self._begin(domain, domain_name, use_cache):
            return entry

        shot = self._private_screenshot()
        try:
            result = self.fetcher.fetch_both(page_url(domain), str(shot))
            # The fetcher writes where it is told; it reports an empty path when the
            # capture failed.
            written = shot if result.screenshot_path and shot.exists() else None
            return self._entry_from_result(
                domain, domain_name, result, written, use_cache
            )
        except Exception as e:
            logger.error(
                f"Exception during data collection for {without_userinfo(domain)}: {e}"
            )
            return self._failure_entry(domain, domain_name, str(e))
        finally:
            shot.unlink(missing_ok=True)

    def _private_screenshot(self) -> Path:
        """A screenshot path no other fetch writes to, beside the cached ones.

        Returns:
            Path: ``images/<random>.partial``. Not named for the page: added to a long
            host name, the random part went past the file system's limit.
        """
        return self.images_dir / f"{uuid.uuid4().hex}.partial"

    def collect_batch(
        self,
        domains: list[str],
        collection_id: str | None = None,
        use_cache: bool = True,
        save_metadata: bool = True,
        batch_size: int = 10,
    ) -> dict:
        """Collect data for large batches of domains with optimized parallel processing.

        Args:
            domains: List of domain names or URLs. A single string raises
                ``TypeError``.
            collection_id: Optional identifier for this collection
            use_cache: Whether to use cached data when available
            save_metadata: Whether to save collection metadata to file
            batch_size: Pages per chunk; each chunk is fetched, then cached.

        Returns:
            Dictionary with collection metadata and file paths

        Raises:
            ValueError: If an argument is invalid.
        """
        domains = input_list(domains)
        batch_size = positive_count("batch_size", batch_size)
        if not domains:
            raise ValueError("domains list cannot be empty")

        collection_id = collection_id or str(uuid.uuid4())
        self.fetcher.commoncrawl = None
        collection_start = datetime.now(UTC)

        logger.info(f"Starting batch data collection for {len(domains)} domains")

        # One fetch per page per call, across chunks too: chunk the distinct pages,
        # then give every input its page's entry.
        first: dict[str, str] = {}
        for domain in domains:
            first.setdefault(page_url(domain), domain)
        unique = list(first.values())
        all_results = []

        for i in range(0, len(unique), batch_size):
            batch = unique[i : i + batch_size]
            logger.info(
                f"Processing batch {i // batch_size + 1}/{(len(domains) - 1) // batch_size + 1}"
            )

            try:
                batch_results = self._collect_batch_parallel(batch, use_cache)
                all_results.extend(batch_results)
            except Exception as e:
                logger.error(f"Batch {i // batch_size + 1} failed: {e}")
                # Create error entries for failed batch
                for domain in batch:
                    all_results.append(
                        self._failure_entry(
                            domain,
                            domain_of(domain),
                            f"Batch processing failed: {e}",
                        )
                    )

        by_page = {page_url(e["url"]): e for e in all_results}
        all_results = [{**by_page[page_url(d)], "url": d} for d in domains]

        # Create collection metadata
        metadata = {
            "collection_id": collection_id,
            "timestamp": collection_start.isoformat(),
            "config": {
                # Absolute: the paths below are relative to it, and a collection may be
                # replayed from another working directory.
                "cache_dir": str(self.cache_dir.resolve()),
                "archive_date": self.archive_date,
                "fetcher_type": "archive" if self.archive_date else "live",
                "max_parallel": self.max_parallel,
                "batch_size": batch_size,
            },
            "domains": all_results,
            "summary": {
                "total_domains": len(domains),
                "commoncrawl": commoncrawl_counts(all_results),
                "successful": len([d for d in all_results if d["fetch_success"]]),
                "failed": len([d for d in all_results if not d["fetch_success"]]),
                "cached": len([d for d in all_results if d.get("cached", False)]),
            },
        }

        # Save metadata if requested
        if save_metadata:
            metadata_file = self.metadata_dir / f"collection_{collection_id}.json"
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Saved collection metadata to {metadata_file}")

        logger.info(f"Batch data collection complete: {metadata['summary']}")
        return metadata

    def _collect_batch_parallel(
        self, domains: list[str], use_cache: bool
    ) -> list[dict]:
        """Collect data for a batch of domains using parallel fetching.

        Args:
            domains: List of domain names or URLs
            use_cache: Whether to use cached data

        Returns:
            List of domain collection results, one per input, in input order.
        """
        import asyncio

        by_page: dict[str, dict] = {}
        first_input: dict[str, str] = {}
        for domain in domains:
            page = page_url(domain)
            if page in by_page or page in first_input:
                continue
            name = domain_of(domain)
            if entry := self._begin(domain, name, use_cache):
                by_page[page] = entry
            else:
                first_input[page] = domain

        if first_input:
            pages = list(first_input)
            shots = [self._private_screenshot() for _ in pages]
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                fetch_results = loop.run_until_complete(
                    self.fetcher.fetch_batch(
                        [page_url(first_input[p]) for p in pages],
                        [str(shot) for shot in shots],
                    )
                )
                # Results come back one per page, in order: pair them by position. The
                # URL a result reports cannot say which of two spellings it answers.
                for page, shot, result in zip(pages, shots, fetch_results, strict=True):
                    domain = first_input[page]
                    by_page[page] = self._entry_from_result(
                        domain,
                        domain_of(domain),
                        result,
                        shot if result.screenshot_path and shot.exists() else None,
                        use_cache,
                    )
            finally:
                loop.close()
                for shot in shots:
                    shot.unlink(missing_ok=True)

        # One entry per input occurrence, in input order, each its own dict.
        return [{**by_page[page_url(d)], "url": d} for d in domains]

    def load_collection(self, collection_id: str) -> dict:
        """Load previously saved collection metadata.

        Args:
            collection_id: ID of the collection to load

        Returns:
            Collection metadata dictionary. Its ``text_path`` and ``image_path`` are
            absolute, pointing at where each file is now: under this collector's
            directory, or under the recorded one if only the metadata was copied.

        Raises:
            FileNotFoundError: If collection file doesn't exist
        """
        metadata_file = self.metadata_dir / f"collection_{collection_id}.json"

        if not metadata_file.exists():
            raise FileNotFoundError(f"Collection {collection_id} not found")

        with open(metadata_file, encoding="utf-8") as f:
            collection = json.load(f)
        self._locate_files(collection)
        return collection

    def _locate_files(self, collection: dict) -> None:
        """Make a loaded collection's file paths absolute, wherever the files now are.

        Paths are recorded relative to the cache directory, which may have stayed put
        (only the metadata copied) or moved (the whole cache copied elsewhere). Each
        file is looked for under the recorded directory first, since that is the
        capture the metadata describes (a relative record is read from the working
        directory, as it was written), then under this collector's, file by file, so
        one missing file fails only its own row. A file found in neither place
        points at this collector's directory.
        ``config.cache_dir`` names the one directory the files were found in, or this
        collector's when they are split or missing.

        Args:
            collection: A loaded collection, updated in place.
        """
        here = self.cache_dir.resolve()
        config = collection.setdefault("config", {})
        recorded = config.get("cache_dir")
        roots = [Path(recorded).resolve()] if recorded else []
        roots.append(here)
        used = set()
        for entry in collection.get("domains", []):
            for key in ("text_path", "image_path"):
                rel = entry.get(key)
                if not rel or Path(rel).is_absolute():
                    continue
                root = next((r for r in roots if (r / rel).exists()), here)
                used.add(root)
                entry[key] = str(root / rel)
        config["cache_dir"] = str(used.pop() if len(used) == 1 else here)

    def list_collections(self) -> list[dict]:
        """List all available collections.

        Returns:
            List of collection summaries
        """
        collections = []

        for metadata_file in self.metadata_dir.glob("collection_*.json"):
            try:
                with open(metadata_file, encoding="utf-8") as f:
                    metadata = json.load(f)
                self._locate_files(metadata)

                collections.append(
                    {
                        "collection_id": metadata["collection_id"],
                        "timestamp": metadata["timestamp"],
                        "total_domains": metadata["summary"]["total_domains"],
                        "successful": metadata["summary"]["successful"],
                        "failed": metadata["summary"]["failed"],
                        "config": metadata["config"],
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to load collection {metadata_file}: {e}")

        return sorted(collections, key=lambda x: x["timestamp"], reverse=True)
