"""NEXUS AI â€” Intelligent Report Validation Engine.

Evidence-grounded reviewer assistance. This module never verifies a report,
changes report status, or writes to the database.
"""
from __future__ import annotations

from typing import Any
import re

ENGINE_NAME = "NEXUS AI Intelligent Report Validation Engine"
ENGINE_VERSION = "1.0.0"

ALIASES = {
    "flood": "Waterlogging", "flooding": "Waterlogging",
    "water logging": "Waterlogging", "waterlogged": "Waterlogging",
    "garbage": "Waste", "trash": "Waste", "rubbish": "Waste",
    "smog": "Air Pollution", "air quality": "Air Pollution",
    "heatwave": "Extreme Heat", "heat": "Extreme Heat",
}


def _category(value: Any) -> str:
    text = re.sub(r"[_-]+", " ", str(value or "").strip().lower())
    text = re.sub(r"\s+", " ", text)
    return ALIASES.get(text, text.title() if text else "Unclear")


def build_validation_result(report: dict, vision_result: dict) -> dict:
    analysis = vision_result.get("analysis") or {}
    selected = _category(report.get("issue"))
    suggested = _category(analysis.get("suggested_issue"))
    selected_match = analysis.get("selected_category_match", "uncertain")
    alignment = analysis.get("description_alignment") or {}
    alignment_status = alignment.get("status", "insufficient_information")
    alignment_reason = str(alignment.get("reason") or "The model did not provide enough evidence to compare the description.")[:700]
    quality = (analysis.get("image_quality") or {}).get("clarity", "uncertain")
    observations = analysis.get("observations") or []
    flags = []
    recommendations = []

    if selected_match == "mismatch" or (suggested != "Unclear" and selected != "Unclear" and suggested != selected):
        flags.append({"code": "CATEGORY_MISMATCH", "severity": "review", "message": f"Submitted category is {selected}; image analysis suggests {suggested}."})
        recommendations.append("Review the selected category against the original image and report context.")
    elif selected_match == "uncertain":
        flags.append({"code": "CATEGORY_UNCERTAIN", "severity": "information", "message": "The image does not provide enough evidence to confidently compare the selected category."})

    if not str(report.get("description") or "").strip():
        flags.append({"code": "DESCRIPTION_MISSING", "severity": "information", "message": "The reporter did not provide a description."})
        recommendations.append("If possible, request a short description of what happened and when it was observed.")
    elif alignment_status == "inconsistent":
        flags.append({"code": "DESCRIPTION_IMAGE_INCONSISTENCY", "severity": "review", "message": alignment_reason})
        recommendations.append("Compare the original description with the image and request clarification if needed.")
    elif alignment_status == "insufficient_information":
        flags.append({"code": "DESCRIPTION_ALIGNMENT_UNCLEAR", "severity": "information", "message": alignment_reason})
        recommendations.append("Manually compare the report description with the submitted image.")

    if quality in {"low", "uncertain"} or not observations:
        flags.append({"code": "LIMITED_IMAGE_EVIDENCE", "severity": "information", "message": "Image clarity or visible evidence may be insufficient for a reliable assessment."})
        recommendations.append("Inspect the original image; request clearer evidence only if necessary.")

    latitude = report.get("latitude")
    longitude = report.get("longitude")
    coordinates_present = latitude is not None and longitude is not None
    if not coordinates_present:
        flags.append({"code": "COORDINATES_MISSING", "severity": "information", "message": "No latitude/longitude coordinates are stored for this report."})
        recommendations.append("Check the reported place manually or obtain coordinates from a trusted source.")

    recommendations.extend((analysis.get("review") or {}).get("recommended_checks") or [])
    # De-duplicate while preserving order.
    recommendations = list(dict.fromkeys(str(x)[:500] for x in recommendations if str(x).strip()))[:10]

    review_needed = True
    review_status = "inconsistency_flagged" if any(x["severity"] == "review" for x in flags) else "no_major_inconsistency_detected"
    return {
        "success": True,
        "feature": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "report_id": report.get("id"),
        "validation_status": review_status,
        "submitted_category": selected,
        "image_suggested_category": suggested,
        "category_comparison": selected_match,
        "description_alignment": {"status": alignment_status, "reason": alignment_reason},
        "image_evidence_quality": quality,
        "visible_observation_count": len(observations),
        "location_assessment": {
            "coordinates_recorded": coordinates_present,
            "reported_location": str(report.get("location") or "")[:250],
            "location_verified": False,
            "note": "An image cannot independently verify the reported geographic location."
        },
        "flags": flags,
        "recommended_reviewer_actions": recommendations,
        "human_review_required": review_needed,
        "database_modified": False,
        "disclaimer": "This engine flags inconsistencies and missing evidence for reviewer attention. It does not determine whether a report is genuine or whether an environmental event is confirmed."
    }

