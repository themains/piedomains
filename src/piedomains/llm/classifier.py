"""LLM-based domain classification using modern language models."""

from __future__ import annotations

import base64
import json
import os
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import litellm
from PIL import Image

from ..logs import get_logger
from ..outcomes import ErrorCode
from .prompts import get_classification_prompt, get_multimodal_prompt
from .response_parser import parse_llm_response

if TYPE_CHECKING:
    from .config import LLMConfig

logger = get_logger(__name__)

MODES = ("text", "image", "multimodal")

# Used when the caller configures no categories.
_DEFAULT_CATEGORIES = ["news", "shopping", "social", "tech", "finance", "education"]


_NOTHING_COLLECTED = (
    ErrorCode.MISSING_INPUT_PATH.value,
    ErrorCode.MISSING_SCREENSHOT.value,
)


def _one_category(result: dict) -> list[dict[str, float | str]]:
    """Wrap an LLM's single answer in the shared `categories` shape.

    The ML classifiers report every label above a probability threshold. An LLM is asked
    for one category and returns one, so this is always a single entry -- but the field
    has to exist and have the same shape, or a caller iterating `row["categories"]` works
    on some backends and raises on others.

    Args:
        result: A result row with `category` and `confidence` already set.

    Returns:
        list[dict[str, float | str]]: One entry, or empty when nothing was predicted.
    """
    category = result.get("category")
    if not category:
        return []
    return [{"category": category, "probability": result.get("confidence") or 0.0}]


class LLMClassifier:
    """LLM-based domain classifier using multiple AI providers.

    This classifier leverages modern language models through the litellm
    library to classify domains based on text content and/or screenshots.

    Attributes:
        config: LLM configuration settings
        usage_stats: Dictionary tracking API usage and costs
    """

    def __init__(self, config: LLMConfig) -> None:
        """Initialize LLM classifier.

        Args:
            config: LLM configuration object


        """
        self.config = config
        self.usage_stats = {
            "total_requests": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "errors": 0,
        }

        # Test the configuration
        self._test_connection()

    def _test_connection(self) -> None:
        """Test LLM connection and configuration."""
        if not self.config.api_key:
            logger.warning(
                f"No API key configured for {self.config.provider}. "
                "Classification will fail without valid credentials."
            )
            return

        try:
            # Simple test request
            params = self.config.to_litellm_params()
            params["max_tokens"] = 5  # Override for test (use minimal tokens)

            litellm.completion(
                **params,
                messages=[{"role": "user", "content": "Hello"}],
            )
            logger.info(f"LLM connection test successful for {self.config.provider}")
        except Exception as e:
            logger.warning(f"LLM connection test failed: {e}")

    @staticmethod
    def _response_text(response: Any) -> str:
        """Extract the assistant message text from a litellm completion.

        Args:
            response: The object returned by ``litellm.completion``.

        Returns:
            str: The assistant message content.

        Raises:
            ValueError: If the response carries no choices or no content.
        """
        choices = getattr(response, "choices", None)
        if not choices:
            raise ValueError("LLM response contained no choices")
        content = getattr(getattr(choices[0], "message", None), "content", None)
        if content is None:
            raise ValueError("LLM response contained no message content")
        return str(content)

    def _complete(self, content: str | list[dict[str, Any]]) -> str:
        """Send one user message and return the reply's text.

        Args:
            content: The prompt, or litellm content parts (text and an image).

        Returns:
            str: The assistant message content.
        """
        response = litellm.completion(
            **self.config.to_litellm_params(),
            messages=[{"role": "user", "content": content}],
        )
        self._update_usage_stats(response)
        return self._response_text(response)

    def _answer(self, domain: str, content: str | list[dict[str, Any]]) -> dict:
        """Ask the model about one domain.

        Args:
            domain: Domain being classified.
            content: The prompt, or litellm content parts.

        Returns:
            dict: ``domain``, ``category``, ``confidence``, ``reasoning``, ``error`` and
            ``error_code``. A request that fails, or a reply that names no configured
            category, has no category and is an ``llm_error``.
        """
        try:
            parsed = parse_llm_response(
                self._complete(content), self.config.categories or _DEFAULT_CATEGORIES
            )
        except Exception as e:
            logger.error(f"LLM classification failed for {domain}: {e}")
            self.usage_stats["errors"] += 1
            return self._no_answer(domain, f"LLM error: {e}", ErrorCode.LLM_ERROR)
        return {
            "domain": domain,
            "category": parsed["category"],
            "confidence": parsed["confidence"],
            "reasoning": parsed["reasoning"],
            "error": None,
            "error_code": None,
        }

    @staticmethod
    def _no_answer(domain: str, error: str, code: ErrorCode) -> dict:
        """A result for a domain the model gave no answer for.

        Args:
            domain: Domain being classified.
            error: What went wrong.
            code: Its error code.

        Returns:
            dict: The same keys as an answer, with no category.
        """
        return {
            "domain": domain,
            "category": None,
            "confidence": None,
            "reasoning": None,
            "error": error,
            "error_code": code.value,
        }

    def _update_usage_stats(self, response: Any) -> None:
        """Update usage statistics."""
        self.usage_stats["total_requests"] += 1

        if hasattr(response, "usage") and response.usage:
            if hasattr(response.usage, "total_tokens"):
                self.usage_stats["total_tokens"] += response.usage.total_tokens

            # Rough cost estimation (varies by model)
            # These are approximate rates as of 2024
            cost_per_1k_tokens = {
                "gpt-4": 0.03,
                "gpt-4o": 0.005,
                "claude-3": 0.015,
                "gemini-pro": 0.001,
            }

            model_key = next(
                (k for k in cost_per_1k_tokens if k in self.config.model.lower()),
                "gpt-4",  # default
            )

            estimated_cost = (
                self.usage_stats["total_tokens"] / 1000 * cost_per_1k_tokens[model_key]
            )
            self.usage_stats["estimated_cost_usd"] = estimated_cost

        # Check cost limits
        if (
            self.config.cost_limit_usd > 0
            and self.usage_stats["estimated_cost_usd"] > self.config.cost_limit_usd
        ):
            logger.warning(
                f"Cost limit ${self.config.cost_limit_usd} exceeded! "
                f"Current cost: ${self.usage_stats['estimated_cost_usd']:.4f}"
            )

    def _encode_image(self, image_path: str | Path) -> str | None:
        """Encode image to base64 data URL."""
        try:
            image_path = Path(image_path)
            if not image_path.exists():
                logger.error(f"Image file not found: {image_path}")
                return None

            # Open and resize image if needed
            with Image.open(image_path) as img:
                # Convert to RGB if needed
                if img.mode != "RGB":
                    img = img.convert("RGB")

                # Resize if too large (most models have limits)
                max_size = 1024
                if max(img.size) > max_size:
                    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

                # Convert to base64
                buffer = BytesIO()
                img.save(buffer, format="JPEG", quality=85)
                img_data = buffer.getvalue()

                b64_data = base64.b64encode(img_data).decode("utf-8")
                return f"data:image/jpeg;base64,{b64_data}"

        except Exception as e:
            logger.error(f"Error encoding image {image_path}: {e}")
            return None

    def get_usage_stats(self) -> dict[str, Any]:
        """Get current usage statistics."""
        return self.usage_stats.copy()

    def reset_usage_stats(self) -> None:
        """Reset usage statistics."""
        self.usage_stats = {
            "total_requests": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "errors": 0,
        }

    def classify_text(
        self,
        domains: list[str],
        content_dict: dict[str, str],
        custom_instructions: str | None = None,
    ) -> list[dict]:
        """Classify domains using text content with LLM.

        Args:
            domains: List of domain names
            content_dict: Dict mapping domain to text content
            custom_instructions: Guidance added to every prompt on how to choose

        Returns:
            list[dict]: One dict per domain with keys: domain, category,
                confidence, reasoning, error, error_code. ``category`` is None when
                there was no text or the model gave no usable answer.
        """
        results = []
        for domain in domains:
            text = content_dict.get(domain, "")
            if not text.strip():
                results.append(
                    self._no_answer(
                        domain, "No text content available", ErrorCode.EMPTY_TEXT
                    )
                )
                continue
            prompt = get_classification_prompt(
                domain,
                text,
                self.config.categories or _DEFAULT_CATEGORIES,
                custom_instructions=custom_instructions,
            )
            results.append(self._answer(domain, prompt))
        return results

    def classify_multimodal(
        self,
        domains: list[str],
        content_dict: dict[str, str],
        screenshot_dict: dict[str, str],
        custom_instructions: str | None = None,
    ) -> list[dict]:
        """Classify domains using screenshots, with text content where there is any.

        Args:
            domains: List of domain names
            content_dict: Dict mapping domain to text content
            screenshot_dict: Dict mapping domain to screenshot path
            custom_instructions: Guidance added to every prompt on how to choose

        Returns:
            list[dict]: One dict per domain, as from ``classify_text``. Without a
                readable screenshot the text alone is used; without either it is a
                ``missing_screenshot`` error.
        """
        results = []
        for domain in domains:
            path = screenshot_dict.get(domain)
            image = self._encode_image(path) if path else None
            text = content_dict.get(domain, "")
            if image is None and not text.strip():
                # Never ask on the domain name alone: the reply would be a guess.
                results.append(
                    self._no_answer(
                        domain,
                        f"No text, and no readable screenshot: {path}",
                        ErrorCode.MISSING_SCREENSHOT,
                    )
                )
                continue
            prompt = get_multimodal_prompt(
                domain,
                text,
                self.config.categories or _DEFAULT_CATEGORIES,
                has_screenshot=image is not None,
                custom_instructions=custom_instructions,
            )
            parts = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image}},
            ]
            results.append(self._answer(domain, parts if image else prompt))
        return results

    def _classify_files(
        self,
        domain: str,
        text_path: str | None,
        image_path: str | None,
        mode: str,
        cache_dir: str,
        custom_instructions: str | None,
    ) -> dict:
        """Classify one page from its saved files.

        Args:
            domain: Domain being classified.
            text_path: Its HTML file, absolute or relative to ``cache_dir``.
            image_path: Its screenshot, absolute or relative to ``cache_dir``.
            mode: "text", "image", or "multimodal".
            cache_dir: Directory relative paths are under.
            custom_instructions: Guidance added to the prompt on how to choose

        Returns:
            dict: The result-row fields the model's answer decides.
        """
        from ..extract.text import TextProcessor

        if mode == "text" and not text_path:
            return {
                "error": "No page text was collected",
                "error_code": ErrorCode.MISSING_INPUT_PATH.value,
            }
        if mode == "image" and not image_path:
            return {
                "error": "No screenshot was collected",
                "error_code": ErrorCode.MISSING_SCREENSHOT.value,
            }

        # Joining an absolute path replaces cache_dir.
        text = ""
        if mode != "image" and text_path:
            try:
                html = (Path(cache_dir) / str(text_path)).read_text(encoding="utf-8")
                # Without link words: they were measured for the text model only.
                text = TextProcessor.page_texts(html).countable
            except FileNotFoundError:
                if mode == "text" or not image_path:
                    return {
                        "error": f"HTML file not found: {text_path}",
                        "error_code": ErrorCode.MISSING_INPUT_PATH.value,
                    }

        if mode == "text":
            (answer,) = self.classify_text(
                [domain], {domain: text}, custom_instructions
            )
        else:
            shots = {domain: str(Path(cache_dir) / image_path)} if image_path else {}
            (answer,) = self.classify_multimodal(
                [domain], {domain: text}, shots, custom_instructions
            )
        return {
            "category": answer["category"],
            "confidence": answer["confidence"],
            "reason": answer["reasoning"],
            "error": answer["error"],
            "error_code": answer["error_code"],
        }

    def classify_from_paths(
        self,
        data_paths: list[dict],
        output_file: str | None = None,
        mode: str = "text",
        cache_dir: str = "cache",
        custom_instructions: str | None = None,
    ) -> list[dict]:
        """Classify domains using files from collected data paths.

        Args:
            data_paths: List of dicts with domain data containing text_path/image_path, domain, etc.
            output_file: Optional path to save JSON results
            mode: Classification mode - "text", "image", or "multimodal"
            cache_dir: Directory the ``text_path``/``image_path`` entries are
                relative to
            custom_instructions: Guidance added to every prompt on how to choose

        Returns:
            List of classification result dictionaries (JSON format)

        Raises:
            ValueError: If ``mode`` is not one of ``MODES``.

        Example:
            >>> classifier = LLMClassifier(config)
            >>> data = [{"domain": "cnn.com", "text_path": "html/cnn.com.html", ...}]
            >>> results = classifier.classify_from_paths(data, mode="text")
            >>> print(results[0]["category"])
            news
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        results = []

        for domain_data in data_paths:
            domain = domain_data.get("domain")
            text_path = domain_data.get("text_path")
            image_path = domain_data.get("image_path")

            result = {
                "url": domain_data.get("url", domain),
                "domain": domain,
                "text_path": text_path,
                "image_path": image_path,
                "date_time_collected": domain_data.get("date_time_collected"),
                "model_used": f"{mode}/llm_{self.config.provider}_{self.config.model}",
                "category": None,
                "confidence": None,
                # Present so every classifier returns the same shape. An LLM answers with
                # one category, so this carries at most that one -- but a caller reading
                # `row["categories"]` must not KeyError depending on which backend ran.
                "categories": [],
                "raw_predictions": None,
                "reason": None,
                "error": None,
                "error_code": None,
            }

            if not domain:
                result["error"] = "Missing domain"
                results.append(result)
                continue

            try:
                result.update(
                    self._classify_files(
                        domain,
                        text_path,
                        image_path,
                        mode,
                        cache_dir,
                        custom_instructions,
                    )
                )
                result["categories"] = _one_category(result)
            except Exception as e:
                result["error"] = f"Classification error: {e}"
            if not text_path and result["error_code"] in _NOTHING_COLLECTED:
                # The fetcher knows why there is no text (the page rendered 11 words).
                result["error"] = domain_data.get("error") or result["error"]
                result["error_code"] = (
                    domain_data.get("error_code") or result["error_code"]
                )

            results.append(result)

        # Save results if output file specified
        if output_file:
            # Create results directory if needed
            output_dir = os.path.dirname(output_file)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            # Add metadata
            output_data = {
                "inference_timestamp": datetime.now(UTC).isoformat(),
                "model_used": f"{mode}/llm_{self.config.provider}_{self.config.model}",
                "total_domains": len(data_paths),
                "successful": len([r for r in results if r["category"] is not None]),
                "failed": len([r for r in results if r["error"] is not None]),
                "usage_stats": self.get_usage_stats(),
                "results": results,
            }

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2)

            logger.info(f"Saved LLM classification results to {output_file}")

        return results

    def classify_from_data(
        self,
        collection_data: dict,
        output_file: str | None = None,
        mode: str = "text",
        custom_instructions: str | None = None,
    ) -> list[dict]:
        """Classify domains using collection metadata from DataCollector.

        Args:
            collection_data: Collection metadata dict from DataCollector.collect()
            output_file: Optional path to save JSON results
            mode: Classification mode - "text", "image", or "multimodal"
            custom_instructions: Guidance added to every prompt on how to choose

        Returns:
            list[dict]: One row per fetched page, in order.

        Example:
            >>> from piedomains import DataCollector
            >>> collector = DataCollector()
            >>> data = collector.collect(["cnn.com"])
            >>> classifier = LLMClassifier(config)
            >>> results = classifier.classify_from_data(data, mode="multimodal")
        """
        # Extract domain data from collection metadata
        domains_data = collection_data.get("domains", [])

        # On fetch_success alone, as the other classifiers do: a page that lacks what the
        # mode needs gets a row that says so.
        valid_domains = [d for d in domains_data if d.get("fetch_success")]

        if not valid_domains:
            logger.warning("No fetched pages in the collection")
            return []

        # Extract cache_dir from collection config for path resolution
        cache_dir = collection_data.get("config", {}).get("cache_dir", "cache")

        return self.classify_from_paths(
            valid_domains, output_file, mode, cache_dir, custom_instructions
        )
