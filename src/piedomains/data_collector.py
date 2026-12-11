#!/usr/bin/env python3
"""Data collector for piedomains - separates data collection from inference.

This module provides clean separation between data fetching and classification,
enabling reusability, transparency, and reproducibility.
"""

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .config import get_config
from .fetchers import FetchResult, get_fetcher, with_scheme
from .piedomains_logging import get_logger

logger = get_logger()


def _page(text: str) -> str:
    """The page an input names, as one string: used to dedupe and to name cache files.

    Scheme, path, query and fragment all count: `http` and `https`, `/catalog` and
    `/catalog/`, and `/#/news` and `/#/shop` (client-side routes) can each be
    different pages. Spellings of the same page agree: `a.com`, `https://a.com`
    and `https://A.com/` are one page.

    Args:
        text: A domain or URL, as the caller gave it.

    Returns:
        str: The page's identity.
    """
    try:
        parts = urlsplit(with_scheme(text))
        return urlunsplit(
            (
                parts.scheme.lower(),
                parts.netloc.lower(),
                parts.path or "/",
                parts.query,
                parts.fragment,
            )
        )
    except ValueError:
        # Unparseable (a truncated IPv6 literal): its own page; the fetch reports it.
        return text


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
            max_parallel: Maximum parallel fetching operations
        """
        self.config = get_config()
        self.cache_dir = Path(cache_dir)
        self.archive_date = archive_date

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
            domains: List of domain names or URLs to collect data for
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
        if not domains:
            raise ValueError("domains list cannot be empty")

        collection_id = collection_id or str(uuid.uuid4())
        collection_start = datetime.now(UTC)

        logger.info(f"Starting data collection for {len(domains)} domains")

        # One fetch per page per call, however many inputs name it ("a.com" and
        # "https://a.com" are one page), then one entry per input, in input order.
        by_page: dict[str, dict] = {}
        for domain in domains:
            page = _page(domain)
            if page not in by_page:
                by_page[page] = self._collect_single_domain(domain, use_cache)
        collected_domains = [{**by_page[_page(d)], "url": d} for d in domains]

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
        """Build the cache filename stem for an input.

        A page other than the site root gets its own key, made from a hash of its path
        and query: keyed by domain alone, ``example.com/news`` and ``example.com/shop``
        shared one set of files and one prediction. The archive date is part of the
        key too, or a live fetch and a 2010 snapshot overwrite each other.

        Args:
            url: A domain or URL, as the caller gave it.

        Returns:
            str: Filename stem, unique per (page, archive_date).
        """
        # Hosts are case-insensitive; `NEWS.example` and `news.example` are one site.
        stem = self._parse_domain_name(url).lower()
        page = _page(url)
        # The site root over https keeps the bare stem; any other page gets a hash of
        # its full identity, so pages that differ only by scheme, a trailing slash or
        # a fragment route never share files.
        if page != f"https://{stem}/":
            stem += "_" + hashlib.sha256(page.encode()).hexdigest()[:12]
        if self.archive_date:
            stem += f"@{self.archive_date}"
        return stem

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
        missing one modality.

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
        if not (html_file.exists() and image_file.exists()):
            return None
        try:
            saved = json.loads(record.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Missing, unreadable or truncated: a miss, not a crash.
            return None
        if not isinstance(saved, dict) or not saved.get("fetch_success"):
            return None
        logger.info(f"Using cached data for {domain_name}")
        return {**saved, "url": url, "domain": domain_name, "cached": True}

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
        self, url: str, domain_name: str, result: FetchResult, screenshot: Path | None
    ) -> dict:
        """Save a fetch result to the cache and describe it.

        Args:
            url: The caller's input for this domain.
            domain_name: Parsed domain name.
            result: What the fetcher returned.
            screenshot: Where the screenshot was written, or ``None`` if none was.

        Returns:
            dict: The entry, with every field present.
        """
        if not result.success:
            logger.warning(f"Failed to fetch data for {url}: {result.error}")
            return self._failure_entry(
                url, domain_name, result.error, result.error_code
            )

        html_file, image_file, record = self._paths(url)
        try:
            # A refresh that yields less than the cached copy must not leave the old
            # files behind.
            if result.html:
                html_file.write_text(result.html, encoding="utf-8")
            else:
                html_file.unlink(missing_ok=True)
            if screenshot is None:
                image_file.unlink(missing_ok=True)
        except OSError as e:
            logger.error(f"Could not save {url} to the cache: {e}")
            return self._failure_entry(
                url, domain_name, f"could not save to cache: {e}"
            )

        entry = {
            "url": url,
            "domain": domain_name,
            # Advertise each modality only if it was written. A page that renders but
            # yields almost no text succeeds with a screenshot and no HTML.
            "text_path": (
                str(html_file.relative_to(self.cache_dir)) if result.html else None
            ),
            "image_path": (
                str(screenshot.relative_to(self.cache_dir)) if screenshot else None
            ),
            # "live" or "archive": a bot-walled page recovered from archive.org is not
            # the site as it stands today, and the caller has to be able to see that.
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
            "title": result.title or None,
            "meta_description": result.meta_description or None,
        }
        saved = {k: v for k, v in entry.items() if k not in ("url", "domain", "cached")}
        try:
            partial = record.with_suffix(".json.partial")
            partial.write_text(json.dumps(saved), encoding="utf-8")
            partial.replace(record)
        except OSError as e:
            # The files are written and the entry is right; only the next cache hit
            # is lost, and it becomes a fetch.
            logger.warning(f"Could not save the fetch record for {url}: {e}")
        return entry

    def _invalidate(self, url: str, domain_name: str) -> dict | None:
        """Drop a page's fetch record before its files are replaced.

        The fetcher writes the screenshot straight to its cache path. If the record
        survived a refresh that then failed, the next cache hit described the new
        screenshot with the old fetch: archived HTML, an old capture time, and a
        live screenshot. With the record gone first, any failure is a cache miss.

        Args:
            url: The caller's input.
            domain_name: Parsed domain name.

        Returns:
            dict | None: A failure entry if the record could not be removed.
        """
        try:
            self._paths(url)[2].unlink(missing_ok=True)
        except OSError as e:
            logger.error(f"Could not update the cache for {url}: {e}")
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
        domain_name = self._parse_domain_name(domain)
        if use_cache and (cached := self._cached_entry(domain, domain_name)):
            return cached
        if failure := self._invalidate(domain, domain_name):
            return failure

        _, image_file, _ = self._paths(domain)
        try:
            result = self.fetcher.fetch_both(with_scheme(domain), str(image_file))
        except Exception as e:
            logger.error(f"Exception during data collection for {domain}: {e}")
            return self._failure_entry(domain, domain_name, str(e))
        # The fetcher writes where it is told; it reports an empty path when the
        # capture failed.
        written = image_file if result.screenshot_path else None
        return self._entry_from_result(domain, domain_name, result, written)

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
            domains: List of domain names or URLs
            collection_id: Optional identifier for this collection
            use_cache: Whether to use cached data when available
            save_metadata: Whether to save collection metadata to file
            batch_size: Number of domains to process in parallel

        Returns:
            Dictionary with collection metadata and file paths


        Raises:
            ValueError: If an argument is invalid.
        """
        if not domains:
            raise ValueError("domains list cannot be empty")

        collection_id = collection_id or str(uuid.uuid4())
        collection_start = datetime.now(UTC)

        logger.info(f"Starting batch data collection for {len(domains)} domains")

        # One fetch per page per call, across chunks too: chunk the distinct pages,
        # then give every input its page's entry.
        first: dict[str, str] = {}
        for domain in domains:
            first.setdefault(_page(domain), domain)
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
                            self._parse_domain_name(domain),
                            f"Batch processing failed: {e}",
                        )
                    )

        by_page = {_page(e["url"]): e for e in all_results}
        all_results = [{**by_page[_page(d)], "url": d} for d in domains]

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
            page = _page(domain)
            if page in by_page or page in first_input:
                continue
            name = self._parse_domain_name(domain)
            if use_cache and (cached := self._cached_entry(domain, name)):
                by_page[page] = cached
            elif failure := self._invalidate(domain, name):
                by_page[page] = failure
            else:
                first_input[page] = domain

        if first_input:
            pages = list(first_input)
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                fetch_results = loop.run_until_complete(
                    self.fetcher.fetch_batch(
                        [with_scheme(first_input[p]) for p in pages],
                        [str(self._paths(first_input[p])[1]) for p in pages],
                    )
                )
            finally:
                loop.close()
            # Results come back one per page, in order: pair them by position. The
            # URL a result reports cannot say which of two spellings it answers.
            for page, result in zip(pages, fetch_results, strict=True):
                domain = first_input[page]
                # The batch fetcher writes where it is told and reports it.
                written = (
                    Path(result.screenshot_path) if result.screenshot_path else None
                )
                by_page[page] = self._entry_from_result(
                    domain, self._parse_domain_name(domain), result, written
                )

        # One entry per input occurrence, in input order, each its own dict.
        return [{**by_page[_page(d)], "url": d} for d in domains]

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

    def _parse_domain_name(self, url_or_domain: str) -> str:
        """Extract clean domain name from URL or domain string."""
        from .piedomain import Piedomain

        return Piedomain.parse_url_to_domain(url_or_domain)
