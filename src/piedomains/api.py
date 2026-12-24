#!/usr/bin/env python3
"""Modern, intuitive API for piedomains domain classification.

This module provides a clean, class-based interface for domain content
classification with support for text analysis, image analysis, and
historical archive.org snapshots.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime
from typing import Any

from .classify.checkpoints import ModelLoadError
from .classify.labels import top_labels

# LLM imports happen lazily when needed
from .config import get_config
from .inputs import archive_date as valid_archive_date
from .inputs import input_list, positive_count
from .logs import bind_context, get_logger
from .outcomes import (
    ErrorCode,
    Stage,
    Status,
    annotate,
    build_report,
    classify_exception,
    failure,
)

logger = get_logger()


class DomainClassifier:
    """Main interface for domain content classification.

    Supports multiple classification approaches:
    - Traditional ML: Text-based, image-based, and combined classification
    - Modern AI: LLM-based classification with multimodal support
    - Historical analysis via archive.org snapshots

    Example (Traditional ML):
        >>> classifier = DomainClassifier()
        >>> run = classifier.classify(["google.com", "facebook.com"])
        >>> for result in run["results"]:
        ...     print(f"{result['domain']}: {result['category']} ({result['confidence']:.3f})")
        google.com: search (0.892)
        facebook.com: socialnet (0.967)

        # Historical analysis
        >>> run = classifier.classify(["google.com"], archive_date="20200101")
        >>> result = run["results"][0]
        >>> print(f"Archive: {result['category']} from {result['date_time_collected']}")

    Example (LLM-based):
        >>> classifier = DomainClassifier()
        >>> classifier.configure_llm(
        ...     provider="openai",
        ...     model="gpt-4o",
        ...     api_key="sk-...",
        ...     categories=["news", "shopping", "social", "tech"]
        ... )
        >>> results = classifier.classify_by_llm(["cnn.com"])
        >>> print(f"LLM: {results[0]['category']} - {results[0]['reason']}")

    Example (Separated workflow):
        >>> collector = DataCollector()
        >>> collection = collector.collect(["example.com"])
        >>> text_results = classifier.classify_from_collection(collection, method="text")
        >>> image_results = classifier.classify_from_collection(collection, method="images")
        >>> # Same collected content, different classification approaches

    JSON Output Schema:
        The core classification methods return a dictionary containing ``results``
        and a run ``report``. Each row in ``results`` has a consistent structure:

        Collection Data Schema (from collect_content)::

            {
                "collection_id": str,       # Unique identifier for collection
                "timestamp": str,           # ISO 8601 collection timestamp
                "config": {
                    "cache_dir": str,       # Cache directory path
                    "archive_date": str,    # Archive.org date (YYYYMMDD) or null
                    "fetcher_type": str,    # "live" or "archive"
                    "max_parallel": int     # Parallel fetch limit
                },
                "domains": [               # List of domain results
                    {
                        "url": str,         # Original input URL/domain
                        "domain": str,      # Parsed domain name
                        "text_path": str,   # HTML file, relative to cache_dir
                        "image_path": str,  # Screenshot, relative to cache_dir
                        # (load_collection makes both absolute)
                        "source": str,      # "live" or "archive"; null on failure
                        "snapshot_timestamp": str,  # Archive capture used, or null
                        "date_time_collected": str,  # ISO 8601, when it was fetched
                        "fetch_success": bool,  # Whether collection succeeded
                        "cached": bool,     # Whether data came from cache
                        "error": str,       # Why a fetch or one modality failed
                        "error_code": str,  # Stable code for that error, or null
                        "title": str,       # Page title, or null
                        "meta_description": str  # Meta description, or null
                    }
                ],
                "summary": {
                    "total_domains": int,   # Total domains requested
                    "successful": int,      # Successfully collected
                    "failed": int           # Failed collections
                }
            }

        Classification Result Schema (from classify methods)::

            [
                {
                    "url": str,             # Original input URL/domain
                    "domain": str,          # Parsed domain name
                    "text_path": str,       # Path to HTML file
                    "image_path": str,      # Path to screenshot
                    "date_time_collected": str,  # ISO 8601, when it was fetched
                    "source": str,          # "live" or "archive"
                    "snapshot_timestamp": str,  # Archive capture used, or null
                    "model_used": str,      # e.g. "text/shallalist_ml"
                    "category": str,        # Highest-scoring category
                    "confidence": float,    # Its probability (0.0-1.0)
                    "categories": [         # Every category above the threshold,
                        {                   # highest first; >=1 entry when classified,
                            "category": str,      # [] when the row failed.
                            "probability": float
                        }
                    ],
                    "reason": str,          # LLM reasoning (null for ML models)
                    "error": str,           # Error if classification failed
                    "raw_predictions": dict,  # Full probability distribution
                    "status": str,          # "ok" or "failed"
                    "stage": str,           # Where it failed: fetch/process/infer
                    "error_code": str,      # Stable failure code, null when ok
                    "retryable": bool       # Whether retrying could help
                }
            ]

        Every row has every key above, null where it does not apply, and there is
        one row per input, in input order.

        Supported Categories:
            The 44 categories in :data:`piedomains.classify.constants.classes`:
            adult, alcohol, automobile, dating, downloads, drugs, education,
            finance, fortunetelling, forum, gamble, government, cooking,
            games, gardening, pets, homestyle, hospitals,
            imagehosting, isp, jobsearch, library, military, movies, music,
            news, politics, radiotv, realestate, humor,
            restaurants, sports, travel,
            wellness, religion, science, searchengines, shopping,
            socialnet, urlshortener, weapons, webmail, parked, unavailable.

            Two kinds of absence, for two different reasons.

            Categories describing how a site is hosted or monetised
            (adv, tracker, spyware, redirector) are absent because a page does
            not state them. So are those asking about delivery mechanism or
            legality rather than subject: games split by whether they are played
            online, radio split by whether it is broadcast, downloads split by
            whether the license permitted them.

            `parked` and `unavailable` are present for the mirror-image reason.
            A domain that resolves to a for-sale page or a server autoindex has
            no site to classify, and saying so is both plainly readable from the
            text and the answer a caller can act on.

            The categories are NOT mutually exclusive, and cannot be while they
            are one flat list. Four questions share the vocabulary -- status,
            topic, risk, and what a site *is* -- so `shopping` and `automobile`
            compete for one slot and a car dealership is honestly both. That is
            why `categories` exists: `category` is the argmax, `categories` is
            everything above `multilabel_threshold` (default 0.10).

            On held-out data that raises the chance the correct label is
            reported from 79.7% to 86.6%, at 1.35 labels per domain -- 65% still
            get exactly one. **That is a recall figure.** The evaluation gold is
            single-label, so it cannot say whether a second label is *correct*,
            only whether the right one is present. Judge extra labels on their
            probabilities, not on that number.

            See classify/taxonomy.py and docs/taxonomy.md.
    """

    def __init__(self, cache_dir: str | None = None):
        """Initialize domain classifier.

        Args:
            cache_dir: Directory for caching downloaded content.
                                     Defaults to "cache" in current directory.
        """
        self.cache_dir = cache_dir or "cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        self._llm_config = None
        self._llm_classifier = None
        logger.info(f"Initialized DomainClassifier with cache_dir: {self.cache_dir}")

    def _run(
        self,
        domains: list[str],
        method: str,
        archive_date: str | datetime | None,
        use_cache: bool,
    ) -> dict:
        """Collect, classify, annotate and report on a batch of domains.

        Shared by every ``classify*`` entry point so that outcome annotation
        and the run report are produced identically regardless of method.

        Args:
            domains: Domain names or URLs to classify. A single string raises ``TypeError``.
            method: One of ``text``, ``images``, ``combined``, ``llm``.
            archive_date: Optional historical date for archive.org analysis.
            use_cache: Whether to reuse cached content.

        Returns:
            dict: ``{"results": [...], "report": {...}}``.

        Raises:
            ValueError: If ``domains`` is empty.
            RuntimeError: If collection broke its one-entry-per-input contract.
        """
        domains = input_list(domains)
        if not domains:
            raise ValueError("domains list cannot be empty")

        run_id = uuid.uuid4().hex[:12]
        started = datetime.now(UTC)
        bind_context(run_id=run_id)
        logger.info(f"Run {run_id} started: {len(domains)} domains, method={method}")

        try:
            collection_data = self.collect_content(
                domains=domains, archive_date=archive_date, use_cache=use_cache
            )
            results = self.classify_from_collection(
                collection_data=collection_data, method=method
            )
            if [r["url"] for r in results] != list(domains):
                raise RuntimeError(
                    "collection does not hold one entry per input, in input order"
                )
            report = build_report(
                results,
                run_id=run_id,
                started_at=started,
                finished_at=datetime.now(UTC),
            )
            logger.info(
                f"Run {run_id} finished: {report['classified']}/{report['total']} "
                f"classified, {report['failed']} failed",
                extra={"by_reason": report["by_reason"]},
            )
            return {"results": results, "report": report}
        finally:
            bind_context(run_id=None)

    def classify(
        self,
        domains: list[str],
        archive_date: str | datetime | None = None,
        use_cache: bool = True,
        *,
        use_screenshots: bool = False,
    ) -> dict:
        """Classify domains from their page text.

        **Screenshots are opt-in, and the reason is measured.** Combining the two models
        by calibrated late fusion was fitted on 1,704 held-out paired domains and scored
        on 1,742 more:

        ===================  ========  ========
        model                accuracy  macro-F1
        ===================  ========  ========
        text only               0.794     0.699
        image only              0.429     0.306
        fused (per-class)       0.798     0.700
        ===================  ========  ========

        +0.001 macro-F1 is noise at that sample size, and the fitted text weight is
        0.973 — the optimizer puts almost nothing on the screenshot. So the default does
        not pay for loading a 350MB vision model and running it per domain.

        Pass ``use_screenshots=True`` to fuse anyway. It is honest about its own value:
        without published fusion weights, or with the screenshot model unavailable, it
        returns the text answer rather than falling back to averaging.

        Args:
            domains: List of domain names or URLs to classify. A single string raises ``TypeError``.
                               e.g., ["google.com", "https://facebook.com/page"]
            archive_date: For historical analysis.
                                                    Format: "YYYYMMDD" or datetime object
            use_cache: Whether to reuse cached content (default: True)
            use_screenshots: Fuse the screenshot model in (default: False). See above for
                what it is worth.

        Returns:
            dict: ``{"results": [...], "report": {...}}``. Each result carries ``url``,
            ``domain``, ``text_path``, ``image_path``, ``date_time_collected``,
            ``model_used``, ``category``, ``confidence``, ``raw_predictions``, plus the
            ``status``/``stage``/``error_code``/``retryable`` outcome fields.

        Example:
            >>> classifier = DomainClassifier()
            >>> run = classifier.classify(["cnn.com", "bbc.com"])
            >>> first = run["results"][0]
            >>> print(f"{first['domain']}: {first['category']}")
            cnn.com: news

        """
        method = "combined" if use_screenshots else "text"
        return self._run(domains, method, archive_date, use_cache)

    def classify_by_text(
        self,
        domains: list[str],
        archive_date: str | datetime | None = None,
        use_cache: bool = True,
    ) -> dict:
        """Classify domains using only text content analysis.

        Faster than combined analysis, good for batch processing or when
        screenshots are not needed.

        Args:
            domains: List of domain names or URLs to classify. A single string raises ``TypeError``.
            archive_date: For historical analysis
            use_cache: Whether to reuse cached content (default: True)

        Returns:
            dict: ``{"results": [...], "report": {...}}``. Result rows contain:
                - url: Original URL/domain input
                - domain: Parsed domain name
                - text_path: Path to collected HTML file
                - image_path: Path to collected screenshot (may be None)
                - date_time_collected: When data was collected (ISO format)
                - model_used: "text/shallalist_ml"
                - category: Text classification prediction
                - confidence: Text confidence score (0-1)
                - reason: None (reasoning field for LLM models)
                - error: Error message if classification failed
                - raw_predictions: Full text probability distribution

        Example:
            >>> classifier = DomainClassifier()
            >>> run = classifier.classify_by_text(["wikipedia.org"])
            >>> result = run["results"][0]
            >>> print(f"{result['domain']}: {result['category']} ({result['confidence']:.3f})")
            wikipedia.org: education (0.823)
        """
        return self._run(domains, "text", archive_date, use_cache)

    def classify_by_images(
        self,
        domains: list[str],
        archive_date: str | datetime | None = None,
        use_cache: bool = True,
    ) -> dict:
        """Classify domains using only homepage screenshot analysis.

        Good for visual content classification, especially when text content
        is minimal or misleading.

        Args:
            domains: List of domain names or URLs to classify. A single string raises ``TypeError``.
            archive_date: For historical analysis
            use_cache: Whether to reuse cached content (default: True)

        Returns:
            dict: ``{"results": [...], "report": {...}}``. Result rows contain:
                - url: Original URL/domain input
                - domain: Parsed domain name
                - text_path: Path to collected HTML file (may be None)
                - image_path: Path to collected screenshot
                - date_time_collected: When data was collected (ISO format)
                - model_used: "image/shallalist_ml"
                - category: Image classification prediction
                - confidence: Image confidence score (0-1)
                - reason: None (reasoning field for LLM models)
                - error: Error message if classification failed
                - raw_predictions: Full image probability distribution

        Example:
            >>> classifier = DomainClassifier()
            >>> run = classifier.classify_by_images(["instagram.com"])
            >>> result = run["results"][0]
            >>> print(f"{result['domain']}: {result['category']} ({result['confidence']:.3f})")
            instagram.com: socialnet (0.912)
        """
        return self._run(domains, "images", archive_date, use_cache)

    def configure_llm(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        categories: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Configure LLM for AI-powered domain classification.

        Args:
            provider: LLM provider ('openai', 'anthropic', 'google', etc.)
            model: Model name ('gpt-4o', 'claude-3-5-sonnet-20241022', 'gemini-1.5-pro')
            api_key: API key for the provider (or set via environment variable)
            categories: The only labels the LLM may answer with, matched without regard to
                case; an answer outside them is an ``llm_error``. Defaults to a short
                general list.
            **kwargs: Additional LLMConfig parameters (temperature, max_tokens, etc.)

        Example:
            >>> classifier = DomainClassifier()
            >>> classifier.configure_llm(
            ...     provider="openai",
            ...     model="gpt-4o",
            ...     api_key="sk-...",
            ...     categories=["news", "shopping", "social", "tech"]
            ... )
        """
        # Import LLM classes - these are required dependencies
        from .llm.classifier import LLMClassifier
        from .llm.config import LLMConfig

        self._llm_config = LLMConfig(
            provider=provider,
            model=model,
            api_key=api_key,
            categories=categories,
            **kwargs,
        )

        self._llm_classifier = LLMClassifier(self._llm_config)
        logger.info(f"Configured LLM: {provider}/{model}")

    def classify_by_llm(
        self,
        domains: list[str],
        custom_instructions: str | None = None,
        use_cache: bool = True,
        mode: str = "text",
    ) -> list[dict]:
        """Classify domains using LLM analysis.

        Args:
            domains: List of domain names to classify. A single string raises ``TypeError``.
            custom_instructions: Guidance added to the prompt on how to choose, such as
                "prefer news over politics". It cannot add a category: an answer outside
                the configured ``categories`` is an ``llm_error``.
            use_cache: Whether to use cached content (default: True)
            mode: LLM mode - "text", "image", or "multimodal" (default: "text")

        Returns:
            list[dict]: One row per input, in input order, a page that could not be
                fetched included. The fields are those of ``classify()``:
                - url: Original URL/domain input
                - domain: Parsed domain name
                - text_path: Path to collected HTML file
                - image_path: Path to collected screenshot (if applicable)
                - date_time_collected: When data was collected (ISO format)
                - model_used: "text/llm_{provider}_{model}" or similar
                - category: LLM classification prediction
                - confidence: LLM confidence score (0-1)
                - reason: LLM reasoning explanation
                - error: Error message if classification failed


        Example:
            >>> classifier = DomainClassifier()
            >>> classifier.configure_llm("openai", "gpt-4o", api_key="sk-...")
            >>> results = classifier.classify_by_llm(["cnn.com", "amazon.com"])
            >>> print(f"{results[0]['domain']}: {results[0]['category']} - {results[0]['reason']}")
            cnn.com: news - This domain contains current events and journalism content


        Raises:
            RuntimeError: If the operation cannot be completed in the current state.
            ValueError: If an argument is invalid.
        """
        if self._llm_classifier is None:
            raise RuntimeError("LLM not configured. Call configure_llm() first.")
        from .llm.classifier import MODES

        # Before the pages are fetched, not after.
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

        domains = input_list(domains)
        if not domains:
            raise ValueError("domains list cannot be empty")

        collection_data = self.collect_content(domains=domains, use_cache=use_cache)
        return self._classify_collection(
            collection_data, "llm", mode=mode, custom_instructions=custom_instructions
        )

    def classify_by_llm_multimodal(
        self,
        domains: list[str],
        custom_instructions: str | None = None,
        use_cache: bool = True,
    ) -> list[dict]:
        """Classify domains using LLM multimodal analysis (text + screenshots).

        Args:
            domains: List of domain names to classify. A single string raises ``TypeError``.
            custom_instructions: Guidance added to the prompt on how to choose, such as
                "prefer news over politics". It cannot add a category: an answer outside
                the configured ``categories`` is an ``llm_error``.
            use_cache: Whether to use cached content (default: True)

        Returns:
            list[dict]: Multimodal LLM classification results in JSON format


        Example:
            >>> classifier = DomainClassifier()
            >>> classifier.configure_llm("openai", "gpt-4o", api_key="sk-...")
            >>> results = classifier.classify_by_llm_multimodal(["cnn.com"])
            >>> print(f"{results[0]['domain']}: {results[0]['category']} - {results[0]['reason']}")
            cnn.com: news - Based on text content and visual layout typical of news websites

        """
        return self.classify_by_llm(
            domains=domains,
            custom_instructions=custom_instructions,
            use_cache=use_cache,
            mode="multimodal",
        )

    def get_llm_usage_stats(self) -> dict | None:
        """Get LLM usage statistics and cost tracking.

        Returns:
            Dictionary with usage stats or None if LLM not configured

        Example:
            >>> classifier = DomainClassifier()
            >>> classifier.configure_llm("openai", "gpt-4o")
            >>> classifier.classify_by_llm(["example.com"])
            >>> stats = classifier.get_llm_usage_stats()
            >>> print(f"Cost: ${stats['estimated_cost_usd']:.4f}")
        """
        if self._llm_classifier is None:
            return None
        return self._llm_classifier.get_usage_stats()

    def collect_content(
        self,
        domains: list[str],
        archive_date: str | datetime | None = None,
        collection_id: str | None = None,
        use_cache: bool = True,
        batch_size: int = 10,
    ) -> dict:
        """Collect website content for domains without performing inference.

        Separates content collection from classification, enabling:
        - Content reuse across multiple models
        - Clear data lineage and inspection
        - Reproducible analysis workflows

        Args:
            domains: List of domain names or URLs to collect content for. A single string raises ``TypeError``.
            archive_date: For historical analysis
            collection_id: Identifier for this collection
            use_cache: Whether to use cached content when available
            batch_size: Pages per chunk; each chunk is fetched, then cached.

        Returns:
            dict: Collection metadata with file paths for downstream inference

        Example:
            >>> classifier = DomainClassifier()
            >>> collection = classifier.collect_content(["cnn.com", "bbc.com"])
            >>> print(collection["domains"][0]["text_path"])
            html/cnn.com.html
        """
        archive_date = valid_archive_date(archive_date)
        domains = input_list(domains)
        batch_size = positive_count("batch_size", batch_size)

        # Import DataCollector
        from .collection import DataCollector

        # Create data collector with appropriate settings
        collector = DataCollector(cache_dir=self.cache_dir, archive_date=archive_date)

        # Collect data using batch processing for efficiency
        if len(domains) > batch_size:
            return collector.collect_batch(
                domains,
                collection_id=collection_id,
                use_cache=use_cache,
                batch_size=batch_size,
            )
        else:
            return collector.collect(
                domains, collection_id=collection_id, use_cache=use_cache
            )

    def classify_from_collection(
        self,
        collection_data: dict,
        method: str = "combined",
        output_file: str | None = None,
    ) -> list[dict]:
        """Perform inference on previously collected content.

        Args:
            collection_data: Collection metadata from collect_content()
            method: Classification method - "text", "images", "combined", or "llm"
            output_file: Path to save JSON results

        Returns:
            list[dict]: Classification results in JSON format

        Example:
            >>> classifier = DomainClassifier()
            >>> collection = classifier.collect_content(["cnn.com"])
            >>> results = classifier.classify_from_collection(collection, method="text")
            >>> print(results[0]["category"])
            news


        Raises:
            ValueError: If an argument is invalid.
        """
        if method not in ["text", "images", "combined", "llm"]:
            raise ValueError("method must be 'text', 'images', 'combined', or 'llm'")
        return self._classify_collection(collection_data, method, output_file)

    def _classify_collection(
        self,
        collection_data: dict,
        method: str,
        output_file: str | None = None,
        **llm_options: Any,
    ) -> list[dict]:
        """Answer every entry of a collection with one annotated row, in order.

        Args:
            collection_data: The collection envelope.
            method: "text", "images", "combined" or "llm".
            output_file: Path to save JSON results.
            **llm_options: ``mode`` and ``custom_instructions`` for the LLM.

        Returns:
            list[dict]: One row per entry.

        Raises:
            ValueError: If ``collection_data`` is not a collection.
            RuntimeError: If a classifier broke its one-row-per-page contract.
        """
        # Row i answers entry i. Classifiers see only the pages that were fetched and
        # return one row per page, in order, so rows are paired with entries by
        # position. Matching by URL or domain paired two spellings, two fetches, or
        # two pages of one site with each other's rows.
        if not isinstance(collection_data, dict) or not isinstance(
            collection_data.get("domains"), list
        ):
            raise ValueError(
                "collection_data must be a collection, with a 'domains' list"
            )
        entries = list(collection_data["domains"])
        fetched = [e for e in entries if e.get("fetch_success")]
        pages = {**collection_data, "domains": fetched}
        # Paths in a collection are relative to the directory it was collected into,
        # which need not be this classifier's.
        recorded = collection_data.get("config", {}).get("cache_dir")
        # A relative recorded directory (collections saved before it was made absolute)
        # says nothing about where it was relative to; use this classifier's.
        cache_dir = (
            recorded if recorded and os.path.isabs(recorded) else str(self.cache_dir)
        )
        if not fetched:
            # Nothing to classify; loading a model here only adds a way to fail.
            return self._maybe_write([_row_for(e, None) for e in entries], output_file)
        try:
            rows = self._classify_pages(pages, method, cache_dir, llm_options)
        except ModelLoadError as e:
            # The pages were fetched and the failed fetches have their own reasons; an
            # exception here would lose both.
            load_failure = failure(ErrorCode.MODEL_LOAD_ERROR, Stage.INFER, str(e))
            rows = [
                {
                    "text_path": entry.get("text_path"),
                    "image_path": entry.get("image_path"),
                    "date_time_collected": entry.get("date_time_collected"),
                    "category": None,
                    **load_failure,
                }
                for entry in fetched
            ]
        if len(rows) != len(fetched):
            raise RuntimeError(
                f"{method} classification returned {len(rows)} rows "
                f"for {len(fetched)} fetched pages"
            )

        classified = iter(rows)
        results = [
            _row_for(entry, next(classified) if entry.get("fetch_success") else None)
            for entry in entries
        ]
        return self._maybe_write(results, output_file)

    def _classify_pages(
        self, pages: dict, method: str, cache_dir: str, llm_options: dict[str, Any]
    ) -> list[dict]:
        """Run one method's models over the fetched pages.

        Args:
            pages: The collection envelope, fetched pages only.
            method: "text", "images", "combined" or "llm".
            cache_dir: Directory the collection's paths are relative to.
            llm_options: Keyword arguments for the LLM classifier; its ``mode`` is
                "multimodal" unless given.

        Returns:
            list[dict]: One result row per page, in order.

        Raises:
            RuntimeError: If the LLM method is asked for before ``configure_llm``.
        """
        if method == "text":
            from .classify.text import TextClassifier

            return TextClassifier(cache_dir=cache_dir).classify_from_data(pages)
        if method == "images":
            from .classify.image import ImageClassifier

            return ImageClassifier(cache_dir=cache_dir).classify_from_data(pages)
        if method == "combined":
            return self._classify_combined(pages, cache_dir)
        llm = self._llm_classifier
        if llm is None:
            raise RuntimeError("LLM not configured. Call configure_llm() first.")
        envelope = {
            **pages,
            "config": {**pages.get("config", {}), "cache_dir": cache_dir},
        }
        return llm.classify_from_data(envelope, **{"mode": "multimodal"} | llm_options)

    def _classify_combined(self, collection_data: dict, cache_dir: str) -> list[dict]:
        """Blend the text and screenshot models into one answer per domain.

        Both models' probabilities are calibrated by their own fitted temperature before
        being mixed, and the mixing weights come from ``fusion.json`` rather than a
        hard-coded average. That is the whole difference from what this used to do: the
        old branch returned the text label every time and averaged a calibrated,
        unnormalized text score against a raw image softmax, so the image model could not
        change an answer, only blur the number attached to it.

        When no fusion weights are published, or the screenshot model is unavailable,
        this returns text-only and says so. It does not fall back to averaging.

        Args:
            collection_data: The collection envelope, fetched pages only.
            cache_dir: Directory the collection's paths are relative to.

        Returns:
            list[dict]: One result row per page, in order.
        """
        from .classify.fusion import fuse_probabilities, load_fusion_weights
        from .classify.text import TextClassifier

        text_classifier = TextClassifier(cache_dir=cache_dir)
        text_rows = text_classifier.classify_from_data(collection_data, None)

        try:
            from .classify.image import ImageClassifier, resolve_image_model

            image_source, revision = resolve_image_model()
            weights = load_fusion_weights(image_source, revision=revision)
            if weights is None:
                logger.info(
                    "No fusion weights published for the screenshot model; "
                    "returning text-only. Run training/fuse.py to fit them."
                )
                return text_rows

            image_classifier = ImageClassifier(cache_dir=cache_dir)
            image_rows = image_classifier.classify_from_data(collection_data, None)
        except Exception as e:
            logger.warning(f"Screenshot model unavailable ({e}); returning text-only")
            return text_rows

        # Both classifiers return one row per page, in order: pair by position. Pairing
        # by domain gave two pages of one site the same screenshot.
        fused: list[dict] = []
        for row, image_row in zip(text_rows, image_rows, strict=True):
            text_probs = row.get("raw_predictions")
            image_probs = image_row.get("raw_predictions")

            if not text_probs and not image_probs:
                fused.append(row)
                continue
            try:
                blended = fuse_probabilities(text_probs, image_probs, weights)
            except ValueError as e:
                # A label-order mismatch mislabels everything while looking healthy.
                # Refuse the blend rather than ship a plausible wrong answer.
                logger.error(f"Cannot fuse {row.get('domain')}: {e}")
                fused.append(row)
                continue

            best = max(blended, key=lambda k: blended[k])
            merged = dict(row)
            if not text_probs:
                # The answer is the screenshot's. Keep the text row's fields (text_path
                # and the rest of the row contract) but not its failure verdict
                # (thin_content), which would mark a page with a prediction as failed.
                merged["error"] = None
                for key in ("error_code", "status", "stage", "retryable"):
                    merged.pop(key, None)
            merged["category"] = best
            merged["confidence"] = blended[best]
            merged["raw_predictions"] = blended
            # Recompute from the fused distribution. `merged = dict(row)` carried the
            # text-only list, so `categories` and `raw_predictions` described different
            # distributions -- the exact disagreement text.py documents as impossible.
            merged["categories"] = top_labels(
                blended, get_config().multilabel_threshold
            )
            merged["model_used"] = "combined/text_image"
            merged["modalities"] = [
                m for m, p in (("text", text_probs), ("image", image_probs)) if p
            ]
            fused.append(merged)

        return fused

    @staticmethod
    def _maybe_write(rows: list[dict], output_file: str | None) -> list[dict]:
        """Write results to disk when a path was given.

        Args:
            rows: Result rows.
            output_file: Where to write, or ``None``.

        Returns:
            list[dict]: The rows, unchanged.
        """
        if output_file:
            import json as _json

            os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as handle:
                report = build_report(rows, run_id=uuid.uuid4().hex[:12])
                _json.dump({"results": rows, "report": report}, handle, indent=2)
        return rows


# Every result row carries these keys, whatever path produced it. A row built from a
# different source dict, or a key popped instead of set to None, otherwise surfaces as
# a KeyError in the caller.
_ROW_DEFAULTS: dict[str, object] = {
    "url": None,
    "domain": None,
    "text_path": None,
    "image_path": None,
    "date_time_collected": None,
    "source": None,
    "snapshot_timestamp": None,
    "model_used": None,
    "category": None,
    "confidence": None,
    "reason": None,
    "error": None,
    "raw_predictions": None,
}
# Collection fields a classifier may not have copied onto its row.
_FROM_COLLECTION = (
    "text_path",
    "image_path",
    "date_time_collected",
    "source",
    "snapshot_timestamp",
    "commoncrawl_status",
)


def _complete_row(row: dict, entry: dict) -> dict:
    """Fill every documented key, taking collection fields from the collection entry.

    Args:
        row: A result row, mutated in place.
        entry: The collection entry for the same input, or ``{}``.

    Returns:
        dict: The same row.
    """
    for key in _FROM_COLLECTION:
        if row.get(key) is None and entry.get(key) is not None:
            row[key] = entry[key]
    for key, default in _ROW_DEFAULTS.items():
        row.setdefault(key, default)
    row.setdefault("categories", [])
    return row


def _row_for(entry: dict, row: dict | None) -> dict:
    """The result row for one collection entry, annotated from that entry alone.

    Args:
        entry: The collection entry for one input.
        row: The classifier's row for it, or ``None`` when its fetch failed.

    Returns:
        dict: A complete, annotated row for the entry's input.
    """
    if row is None:
        message = entry.get("error") or "content fetch failed"
        row = {
            "category": None,
            "error": message,
            "stage": Stage.FETCH.value,
            # Prefer the fetcher's own verdict (e.g. bot_blocked) over guessing from
            # the message text.
            "error_code": entry.get("error_code")
            or classify_exception(RuntimeError(message)).value,
        }
    else:
        row = dict(row)
        row["source"] = entry.get("source") or "live"
        row["snapshot_timestamp"] = entry.get("snapshot_timestamp")
        if row.get("category") is None or row.get("error"):
            row["stage"] = row.get("stage") or Stage.INFER.value
            if not row.get("error_code"):
                # The classifier did not name it; read the message rather than
                # report `unknown` when the message says what happened.
                message = str(row.get("error") or "")
                if "no meaningful text" in message.lower():
                    row["error_code"] = ErrorCode.EMPTY_TEXT.value
                elif "not found" in message.lower():
                    row["error_code"] = ErrorCode.MISSING_INPUT_PATH.value
                elif message:
                    row["error_code"] = classify_exception(RuntimeError(message)).value
                else:
                    row["error_code"] = ErrorCode.UNKNOWN.value
    # A hand-built collection may name an entry by domain alone.
    row["url"] = entry.get("url") or entry.get("domain")
    row["domain"] = entry.get("domain") or entry.get("url")
    ok = row.get("category") is not None and not row.get("error")
    row["status"] = Status.OK.value if ok else Status.FAILED.value
    if ok:
        row["error_code"] = None
    # Derived from the final code, never carried over from a classifier's guess.
    row.pop("retryable", None)
    annotate(row)
    return _complete_row(row, entry)


# Convenience functions for quick access
def _classify_domains_impl(
    domains: list[str],
    method: str = "combined",
    archive_date: str | datetime | None = None,
    cache_dir: str | None = None,
) -> dict:
    """Internal implementation for :func:`classify_domains`."""
    classifier = DomainClassifier(cache_dir)

    if method == "combined":
        return classifier.classify(domains, archive_date, use_screenshots=True)
    elif method == "text":
        return classifier.classify_by_text(domains, archive_date)
    elif method == "images":
        return classifier.classify_by_images(domains, archive_date)
    else:
        raise ValueError("method must be 'combined', 'text', or 'images'")


def classify_domains(
    domains: list[str],
    method: str = "combined",
    archive_date: str | datetime | None = None,
    cache_dir: str | None = None,
) -> dict:
    """Quick domain classification function.

    Args:
        domains: List of domain names or URLs to classify
        method: Classification method - "combined", "text", or "images"
        archive_date: Optional historical date for archive.org analysis
        cache_dir: Optional cache directory override

    Returns:
        dict: ``{"results": [...], "report": {...}}``. Each result row carries
        ``status``, ``stage`` and ``error_code``; the report aggregates counts
        by reason and names the domains that produced nothing.

    Example:
        >>> run = classify_domains(["cnn.com", "github.com"])
        >>> for result in run["results"]:
        ...     print(f"{result['domain']}: {result['category']} ({result['confidence']:.3f})")
        cnn.com: news (0.876)
        github.com: computers (0.892)
        >>> run["report"]["failed"]
        0
    """
    current = globals().get("classify_domains")
    if current is not None and current is not _classify_domains_wrapper:
        return current(
            domains, method=method, archive_date=archive_date, cache_dir=cache_dir
        )

    return _classify_domains_impl(domains, method, archive_date, cache_dir)


# Store original function object for patch detection
_classify_domains_wrapper = classify_domains
