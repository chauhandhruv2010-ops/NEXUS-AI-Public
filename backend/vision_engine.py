"""
NEXUS AI â€” Computer Vision Engine
Phase 3 | Structured Environmental Image Intelligence

Responsibilities:
- Safe image preprocessing
- Gemini vision prompt construction
- Structured JSON parsing and validation
- Environmental evidence normalisation
- Explicit uncertainty and human-review controls

This module does not modify the database.
"""

from __future__ import annotations

import io
import json
import math
import re

from typing import Any

from PIL import (
    Image,
    ImageOps,
    UnidentifiedImageError,
)


ENGINE_VERSION = "3.0.0"

MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_OUTPUT_DIMENSION = 2048
MAX_OUTPUT_BYTES = 6 * 1024 * 1024
MIN_DIMENSION = 32
MAX_PIXELS = 40_000_000

SUPPORTED_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}

SUPPORTED_ISSUES = {
    "Air Pollution",
    "Waterlogging",
    "Flooding",
    "Waste",
    "Water Pollution",
    "Deforestation",
    "Land Degradation",
    "Extreme Heat",
    "Other",
    "Unclear",
}

ALLOWED_CONFIDENCE = {
    "low",
    "moderate",
    "high",
    "uncertain",
}

ALLOWED_EVIDENCE_TYPES = {
    "visible_observation",
    "possible_environmental_relevance",
    "image_limitation",
}

ALLOWED_REVIEW_PRIORITIES = {
    "low",
    "normal",
    "high",
    "urgent",
}


class VisionValidationError(ValueError):
    """Raised when image or vision output validation fails."""


def _clean_text(
    value: Any,
    max_length: int = 1200,
) -> str:
    if not isinstance(value, str):
        return ""

    value = value.strip()

    value = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        "",
        value,
    )

    return value[:max_length]


def _safe_confidence(value: Any) -> str:
    if not isinstance(value, str):
        return "uncertain"

    value = value.strip().lower()

    if value not in ALLOWED_CONFIDENCE:
        return "uncertain"

    return value


def _safe_issue(value: Any) -> str:
    if not isinstance(value, str):
        return "Unclear"

    cleaned = value.strip().lower()

    for issue in SUPPORTED_ISSUES:
        if cleaned == issue.lower():
            return issue

    return "Unclear"


def _safe_priority(value: Any) -> str:
    if not isinstance(value, str):
        return "normal"

    value = value.strip().lower()

    if value not in ALLOWED_REVIEW_PRIORITIES:
        return "normal"

    return value


def preprocess_image(
    content: bytes,
) -> dict:
    """
    Validate and preprocess an uploaded image.

    Returns:
        {
            "content": bytes,
            "mime_type": str,
            "image_format": str,
            "width": int,
            "height": int,
            "original_width": int,
            "original_height": int,
            "resized": bool
        }

    The original uploaded file is never modified.
    """

    if not isinstance(content, bytes) or not content:
        raise VisionValidationError(
            "Image content is empty or invalid."
        )

    if len(content) > MAX_INPUT_BYTES:
        raise VisionValidationError(
            "Image exceeds the permitted input size."
        )

    try:
        with Image.open(
            io.BytesIO(content)
        ) as source:

            detected_format = (
                source.format or ""
            ).upper()

            if detected_format not in SUPPORTED_FORMATS:
                raise VisionValidationError(
                    "Unsupported image format."
                )

            if getattr(
                source,
                "is_animated",
                False,
            ):
                raise VisionValidationError(
                    "Animated images are not supported."
                )

            original_width, original_height = (
                source.size
            )

            if (
                original_width < MIN_DIMENSION
                or original_height < MIN_DIMENSION
            ):
                raise VisionValidationError(
                    "Image dimensions are too small."
                )

            if (
                original_width > 12000
                or original_height > 12000
                or original_width * original_height > MAX_PIXELS
            ):
                raise VisionValidationError(
                    "Image dimensions exceed the permitted limit."
                )

            source.load()

            image = ImageOps.exif_transpose(
                source
            )

            image = image.convert("RGB")

            width, height = image.size

            resized = False

            if max(width, height) > MAX_OUTPUT_DIMENSION:
                image.thumbnail(
                    (
                        MAX_OUTPUT_DIMENSION,
                        MAX_OUTPUT_DIMENSION,
                    ),
                    Image.Resampling.LANCZOS,
                )

                resized = True

            output = io.BytesIO()

            image.save(
                output,
                format="JPEG",
                quality=88,
                optimize=True,
            )

            processed = output.getvalue()

            if len(processed) > MAX_OUTPUT_BYTES:
                output = io.BytesIO()

                image.save(
                    output,
                    format="JPEG",
                    quality=75,
                    optimize=True,
                )

                processed = output.getvalue()

            if len(processed) > MAX_OUTPUT_BYTES:
                raise VisionValidationError(
                    "Processed image exceeds the permitted size."
                )

            return {
                "content": processed,
                "mime_type": "image/jpeg",
                "image_format": "JPEG",
                "width": image.width,
                "height": image.height,
                "original_width": original_width,
                "original_height": original_height,
                "resized": resized,
            }

    except VisionValidationError:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
    ) as error:

        raise VisionValidationError(
            "The uploaded image could not be safely processed."
        ) from error


def build_vision_prompt(
    report: dict,
) -> str:
    """
    Construct a structured, evidence-grounded
    environmental image analysis prompt.
    """

    if not isinstance(report, dict):
        raise VisionValidationError(
            "Invalid report context."
        )

    report_id = report.get("id")

    issue = _clean_text(
        report.get("issue"),
        120,
    )

    location = _clean_text(
        report.get("location"),
        200,
    )

    description = _clean_text(
        report.get("description"),
        2000,
    )

    return f"""
You are NEXUS AI's environmental visual evidence analysis engine.

ENGINE VERSION:
{ENGINE_VERSION}

TASK:
Examine the supplied photograph and identify visible environmental
observations that may be relevant to the associated community report.

REPORT CONTEXT:
Report ID: {report_id}
User-selected issue: {issue or "Not provided"}
Reported location: {location or "Not provided"}
User description: {description or "Not provided"}

STRICT EVIDENCE RULES:

1. Describe only elements genuinely visible in the photograph.
2. Separate direct observations from possible interpretations.
3. Never claim that an image proves pollution, toxicity,
   contamination, disease, or a health hazard.
4. Do not invent measurements, dates, coordinates, or statistics.
5. Do not identify people or infer personal characteristics.
6. Do not infer an exact location from visual surroundings.
7. Do not assume that the user's selected category is correct.
8. If the image is unclear, say so explicitly.
9. Do not manufacture confidence scores.
10. A human reviewer must assess important conclusions.
11. Do not recommend emergency action based only on image interpretation.
12. Never treat the image as independent proof that an event occurred.

SUPPORTED ENVIRONMENTAL CATEGORIES:

- Air Pollution
- Waterlogging
- Flooding
- Waste
- Water Pollution
- Deforestation
- Land Degradation
- Extreme Heat
- Other
- Unclear

Return ONLY one valid JSON object.

REQUIRED JSON STRUCTURE:

{{
  "summary": "Short evidence-grounded visual summary",

  "observations": [
    {{
      "observation": "What is directly visible",
      "evidence_type": "visible_observation",
      "confidence": "low"
    }}
  ],

  "environmental_relevance": [
    {{
      "finding": "Possible environmental relevance",
      "category": "Waste",
      "evidence_type": "possible_environmental_relevance",
      "confidence": "uncertain",
      "reasoning": "Brief explanation"
    }}
  ],

  "suggested_issue": "Unclear",

  "selected_category_match": "uncertain",

  "description_alignment": {{
    "status": "consistent",
    "reason": "Briefly explain whether the user description is supported, contradicted, or cannot be assessed from visible evidence."
  }},

  "image_quality": {{
    "clarity": "uncertain",
    "limitations": []
  }},

  "review": {{
    "required": true,
    "priority": "normal",
    "recommended_checks": []
  }},

  "limitations": [
    "Image analysis cannot independently verify the reported event."
  ]
}}

VALID VALUES:

confidence:
- low
- moderate
- high
- uncertain

selected_category_match:
- match
- mismatch
- uncertain

description_alignment.status:
- consistent
- inconsistent
- insufficient_information

Only mark description_alignment as inconsistent when the visible image clearly contradicts
a concrete claim in the description. If the description is absent, vague, or cannot be
checked from the image, use insufficient_information.

image_quality.clarity:
- low
- moderate
- high
- uncertain

review.priority:
- low
- normal
- high
- urgent

IMPORTANT:
Confidence describes the clarity of visual evidence only.
It is not a calibrated probability or environmental risk score.

Always keep review.required set to true.
"""


def _normalise_string_list(
    value: Any,
    limit: int = 8,
    max_length: int = 500,
) -> list[str]:

    if not isinstance(value, list):
        return []

    results = []

    for item in value:
        cleaned = _clean_text(
            item,
            max_length,
        )

        if cleaned and cleaned not in results:
            results.append(cleaned)

        if len(results) >= limit:
            break

    return results


def _normalise_observations(
    value: Any,
) -> list[dict]:

    if not isinstance(value, list):
        return []

    results = []

    for item in value[:12]:

        if not isinstance(item, dict):
            continue

        observation = _clean_text(
            item.get("observation"),
            700,
        )

        if not observation:
            continue

        results.append({
            "observation": observation,
            "evidence_type": "visible_observation",
            "confidence": _safe_confidence(
                item.get("confidence")
            ),
        })

    return results


def _normalise_relevance(
    value: Any,
) -> list[dict]:

    if not isinstance(value, list):
        return []

    results = []

    for item in value[:10]:

        if not isinstance(item, dict):
            continue

        finding = _clean_text(
            item.get("finding"),
            700,
        )

        if not finding:
            continue

        results.append({
            "finding": finding,
            "category": _safe_issue(
                item.get("category")
            ),
            "evidence_type": (
                "possible_environmental_relevance"
            ),
            "confidence": _safe_confidence(
                item.get("confidence")
            ),
            "reasoning": _clean_text(
                item.get("reasoning"),
                700,
            ),
        })

    return results


def normalise_vision_result(
    data: Any,
) -> dict:
    """
    Validate and normalise Gemini's structured output.

    Unknown fields are discarded.
    Unsupported categories are converted to Unclear.
    Human review is always required.
    """

    if not isinstance(data, dict):
        raise VisionValidationError(
            "Vision output must be a JSON object."
        )

    image_quality = data.get(
        "image_quality",
        {},
    )

    if not isinstance(image_quality, dict):
        image_quality = {}

    review = data.get(
        "review",
        {},
    )

    if not isinstance(review, dict):
        review = {}

    selected_match = data.get(
        "selected_category_match",
        "uncertain",
    )

    if selected_match not in {
        "match",
        "mismatch",
        "uncertain",
    }:
        selected_match = "uncertain"

    clarity = image_quality.get(
        "clarity",
        "uncertain",
    )

    if clarity not in {
        "low",
        "moderate",
        "high",
        "uncertain",
    }:
        clarity = "uncertain"

    suggested_issue = _safe_issue(
        data.get("suggested_issue")
    )

    description_alignment = data.get("description_alignment", {})
    if not isinstance(description_alignment, dict):
        description_alignment = {}
    alignment_status = description_alignment.get("status", "insufficient_information")
    if alignment_status not in {"consistent", "inconsistent", "insufficient_information"}:
        alignment_status = "insufficient_information"

    return {
        "summary": _clean_text(
            data.get("summary"),
            1200,
        ),

        "observations": _normalise_observations(
            data.get("observations")
        ),

        "environmental_relevance": _normalise_relevance(
            data.get("environmental_relevance")
        ),

        "suggested_issue": suggested_issue,

        "selected_category_match": selected_match,

        "description_alignment": {
            "status": alignment_status,
            "reason": _clean_text(description_alignment.get("reason"), 700),
        },

        "image_quality": {
            "clarity": clarity,
            "limitations": _normalise_string_list(
                image_quality.get("limitations")
            ),
        },

        "review": {
            "required": True,
            "priority": _safe_priority(
                review.get("priority")
            ),
            "recommended_checks": _normalise_string_list(
                review.get("recommended_checks"),
                limit=8,
            ),
        },

        "limitations": _normalise_string_list(
            data.get("limitations"),
            limit=10,
        ),

        "engine_version": ENGINE_VERSION,

        "analysis_policy": {
            "database_modified": False,
            "human_review_required": True,
            "confidence_calibrated": False,
            "environmental_condition_verified": False,
        },
    }


def parse_vision_json(
    response: str,
) -> dict:
    """
    Safely extract a JSON object from a model response.
    """

    if not isinstance(response, str):
        raise VisionValidationError(
            "AI response must be text."
        )

    response = response.strip()

    if not response:
        raise VisionValidationError(
            "AI returned an empty response."
        )

    if len(response) > 50000:
        raise VisionValidationError(
            "AI response exceeds the permitted size."
        )

    try:
        parsed = json.loads(response)

    except json.JSONDecodeError:

        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        ).strip()

        try:
            parsed = json.loads(cleaned)

        except json.JSONDecodeError as error:

            raise VisionValidationError(
                "AI returned invalid JSON."
            ) from error

    if not isinstance(parsed, dict):
        raise VisionValidationError(
            "AI response must contain a JSON object."
        )

    return normalise_vision_result(
        parsed
    )


def build_vision_response(
    *,
    report_id: int,
    image_metadata: dict,
    analysis: dict,
    provider: str,
    model: str,
    generated_at: str,
) -> dict:
    """
    Build a consistent API response.
    """

    if not isinstance(image_metadata, dict):
        raise VisionValidationError(
            "Invalid image metadata."
        )

    if not isinstance(analysis, dict):
        raise VisionValidationError(
            "Invalid analysis result."
        )

    return {
        "success": True,

        "feature": "Environmental Computer Vision",

        "engine_version": ENGINE_VERSION,

        "provider": _clean_text(
            provider,
            100,
        ),

        "model": _clean_text(
            model,
            150,
        ),

        "report_id": report_id,

        "image": {
            "format": image_metadata.get(
                "image_format",
                "JPEG",
            ),
            "width": image_metadata.get("width"),
            "height": image_metadata.get("height"),
            "original_width": image_metadata.get(
                "original_width"
            ),
            "original_height": image_metadata.get(
                "original_height"
            ),
            "resized": bool(
                image_metadata.get("resized")
            ),
        },

        "analysis": analysis,

        "human_review_required": True,

        "database_modified": False,

        "generated_at": generated_at,

        "disclaimer": (
            "AI-generated visual observations are not independent "
            "verification of environmental conditions. The system "
            "does not measure pollution, toxicity, contamination, "
            "or environmental severity from an image. Human review "
            "is required before decisions are made."
        ),
    }
