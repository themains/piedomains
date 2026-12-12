"""Response parsing utilities for LLM classification results."""

from __future__ import annotations

import json
import re
from typing import Any

from ..logs import get_logger

logger = get_logger(__name__)


def _configured(category: str, allowed: list[str]) -> str | None:
    """The caller's spelling of a category the model named, if it is theirs.

    Args:
        category: The category as the model wrote it.
        allowed: The caller's categories.

    Returns:
        str | None: The matching entry of ``allowed``, ignoring case and surrounding
        space, or ``None``.
    """
    wanted = category.strip().casefold()
    return next((a for a in allowed if a.strip().casefold() == wanted), None)


def parse_llm_response(response_text: str, allowed: list[str]) -> dict[str, Any]:
    """Parse LLM response into structured classification result.

    Args:
        response_text: Raw response text from LLM
        allowed: The categories the model was offered

    Returns:
        Dictionary with parsed classification data; ``category`` is an entry of
        ``allowed``, spelled as the caller spelled it

    Raises:
        ValueError: If the response cannot be parsed or names another category
    """
    if not response_text:
        raise ValueError("Empty response text")

    # Try to extract JSON from the response
    json_data = _extract_json(response_text)

    if json_data:
        # Models sometimes wrap a single result in a JSON array; unwrap it
        # rather than failing validation on the list.
        if isinstance(json_data, list):
            json_data = json_data[0] if json_data else None
        if isinstance(json_data, dict):
            result = _validate_classification_result(json_data, allowed)
            if not result["valid"]:
                raise ValueError(
                    f"answered {result['category']!r}, which is not one of the "
                    "configured categories"
                )
            return result

    # Fallback: try to parse structured text response
    return _parse_text_response(response_text, allowed)


def parse_batch_response(
    response_text: str, allowed: list[str] | None = None
) -> list[dict[str, Any]]:
    """Parse batch LLM response into list of classification results.

    The returned list carries **no ordering guarantee**. Callers must match results to
    requests by the ``domain`` field, never by position.

    Args:
        response_text: Raw batch response text from LLM
        allowed: Optional list of permitted categories. When given, a category outside it
            is flagged ``valid: False`` and returned rather than dropped, so the caller can
            quarantine it. Without this, an invented category is accepted silently.

    Returns:
        List of dictionaries with parsed classification data

    Raises:
        ValueError: If response cannot be parsed
    """
    if not response_text:
        raise ValueError("Empty response text")

    # Try to extract JSON array from the response
    json_data = _extract_json(response_text)

    if isinstance(json_data, list):
        results = []
        for item in json_data:
            try:
                results.append(_validate_classification_result(item, allowed))
            except ValueError as e:
                logger.warning(f"Skipping invalid batch item: {e}")
                continue
        return results

    # If not a list, try to parse as single item
    if isinstance(json_data, dict):
        return [_validate_classification_result(json_data, allowed)]

    raise ValueError("Could not parse batch response as JSON array or object")


def _extract_json(text: str) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Extract JSON from text response."""
    # Clean the text
    text = text.strip()

    # The whole response first. The single-object patterns below match the *first* object
    # in a JSON array, so trying them first silently truncated every batch reply to one
    # result -- a batch of 10 came back as 1, and the other 9 looked like the model had
    # simply not answered for them.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Then fenced or embedded JSON, arrays before objects for the same reason.
    json_patterns = [
        r"```json\s*(\[.*?\])\s*```",
        r"```\s*(\[.*?\])\s*```",
        r"```json\s*(\{.*?\})\s*```",
        r"```\s*(\{.*?\})\s*```",
        r'(\[[^[\]]*\{[^{}]*"category"[^{}]*\}.*?\])',
        r'(\{[^{}]*"category"[^{}]*\})',
    ]

    for pattern in json_patterns:
        matches = re.findall(pattern, text, re.DOTALL)
        if matches:
            try:
                return json.loads(matches[0])
            except json.JSONDecodeError:
                continue

    # Try to find JSON-like structure without quotes around keys
    try:
        # Simple regex to add quotes around unquoted keys
        fixed_text = re.sub(r"(\w+):", r'"\1":', text)
        return json.loads(fixed_text)
    except json.JSONDecodeError:
        pass

    return None


def _validate_classification_result(
    data: dict[str, Any], allowed: list[str] | None = None
) -> dict[str, Any]:
    """Validate and normalize a classification result."""
    if not isinstance(data, dict):
        raise ValueError("Classification result must be a dictionary")

    # Required fields
    if data.get("category") is None:
        raise ValueError("Classification result missing 'category' field")

    category = str(data["category"]).strip().lower()
    if not category:
        raise ValueError("Category cannot be empty")

    # Membership is checked only when the caller says what the vocabulary is. Flagged
    # rather than raised: an invented label is a fact worth counting, and dropping it
    # here would make it indistinguishable from a domain the model never answered for.
    configured = _configured(category, allowed) if allowed is not None else category
    valid = configured is not None

    # Optional fields with defaults
    confidence = data.get("confidence", 0.5)
    reasoning = data.get("reasoning", "No reasoning provided")

    # Validate confidence
    try:
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            logger.warning(f"Confidence {confidence} out of range [0,1], clamping")
            confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        logger.warning(f"Invalid confidence value: {confidence}, using 0.5")
        confidence = 0.5

    result = {
        "category": configured or category,
        "confidence": confidence,
        "reasoning": str(reasoning).strip(),
        "valid": valid,
        "raw_response": data,
    }
    # Batch replies identify themselves; matching on this is what keeps one document's
    # verdict from being written onto another.
    if "domain" in data:
        result["domain"] = str(data["domain"]).strip().lower()
    return result


def _parse_text_response(text: str, allowed: list[str]) -> dict[str, Any]:
    """Parse non-JSON text response."""
    # One line ending, so `$` below means the end of a line in any reply.
    text = "\n".join(text.strip().splitlines())

    # Prose counts only where it gives its answer outright: the label alone, or a line
    # that reads "Category: <label>" and nothing more of the name ("News Media" is not
    # "News"). A label mentioned elsewhere may be one the reply rejects. Longest first,
    # so "real estate" is not read as "real".
    category = _configured(text.strip("\"'`*. "), allowed)
    labels = "|".join(
        re.escape(a.strip()) for a in sorted(allowed, key=len, reverse=True)
    )
    if category is None:
        answers = {
            _configured(label, allowed)
            for label in re.findall(
                r"^[\W\d]*(?:the\s+)?category(?:\s+is)?[ \t:*\"'`]+"
                rf"({labels})(?=[ \t]*(?:$|[.,;!()\"'*`])|[ \t]+[-\u2013\u2014])",
                text,
                re.IGNORECASE | re.MULTILINE,
            )
        }
        # Two different answers are none.
        category = answers.pop() if len(answers) == 1 else None

    if category is None:
        raise ValueError(f"reply names no configured category: {text[:200]}")

    # Look for confidence
    confidence_patterns = [
        r"confidence[:\s]+([0-9.]+)",
        r"([0-9.]+)\s*confidence",
    ]

    confidence = 0.5
    for pattern in confidence_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                confidence = float(match.group(1))
                confidence = max(0.0, min(1.0, confidence))
                break
            except ValueError:
                continue

    return {
        "category": category,
        "confidence": confidence,
        "reasoning": "Parsed from text response",
        "raw_response": text,
    }
