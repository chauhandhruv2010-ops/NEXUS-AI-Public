"""
NEXUS AI — Machine Learning Engine
Version: 1.0.0

Phase 1 capabilities:
- Environmental issue classification
- Historical environmental pattern analysis
- Geographic hotspot clustering
- Temporal trend analysis
- Anomaly detection
- Explainable rule-based risk indicators
- Model evaluation and confidence reporting

This module does not access or modify the database.
Pass report dictionaries from the existing backend.
"""

from __future__ import annotations

import logging
import math
import re
import threading

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline


# ============================================================
# CONFIGURATION
# ============================================================

ENGINE_NAME = "NEXUS AI Machine Learning Engine"
ENGINE_VERSION = "1.0.0"

MIN_CLASSIFICATION_RECORDS = 12
MIN_RECORDS_PER_CLASS = 2
MIN_ANOMALY_RECORDS = 10

MAX_TRAINING_RECORDS = 10000
MAX_TEXT_LENGTH = 5000

DEFAULT_SEVERITY = {
    "air pollution": 4,
    "waterlogging": 4,
    "flooding": 5,
    "waste": 3,
    "extreme heat": 5,
    "heatwave": 5,
    "water pollution": 4,
    "noise pollution": 2,
    "deforestation": 4,
    "other": 2,
}

SEVERITY_KEYWORDS = {
    "critical": 5,
    "severe": 5,
    "extreme": 5,
    "dangerous": 5,
    "emergency": 5,
    "heavy": 4,
    "major": 4,
    "significant": 4,
    "high": 4,
    "moderate": 3,
    "medium": 3,
    "minor": 2,
    "low": 2,
}

ISSUE_ALIASES = {
    "air": "Air Pollution",
    "air quality": "Air Pollution",
    "pollution": "Air Pollution",
    "smog": "Air Pollution",
    "water": "Waterlogging",
    "flood": "Waterlogging",
    "flooding": "Waterlogging",
    "water logging": "Waterlogging",
    "garbage": "Waste",
    "trash": "Waste",
    "rubbish": "Waste",
    "solid waste": "Waste",
    "heat": "Extreme Heat",
    "heatwave": "Extreme Heat",
    "high temperature": "Extreme Heat",
}

LOCK = threading.RLock()
_MODEL: Optional[Pipeline] = None
_MODEL_CLASSES: list[str] = []
_MODEL_METRICS: dict[str, Any] = {}
_MODEL_TRAINING_SIZE = 0


# ============================================================
# GENERAL UTILITIES
# ============================================================

def _text(value: Any, limit: int = MAX_TEXT_LENGTH) -> str:
    if value is None:
        return ""

    return str(value).strip()[:limit]


def _number(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None

        result = float(value)

        if not math.isfinite(result):
            return None

        return result

    except (ValueError, TypeError, OverflowError):
        return None


def _first(report: dict, *keys: str) -> Any:
    for key in keys:
        value = report.get(key)

        if value is not None and value != "":
            return value

    return None


def _normalize_issue(value: Any) -> str:
    issue = _text(value).lower()

    issue = re.sub(r"[_-]+", " ", issue)
    issue = re.sub(r"\s+", " ", issue).strip()

    if issue in ISSUE_ALIASES:
        return ISSUE_ALIASES[issue]

    return issue.title() if issue else "Unknown"


def _report_text(report: dict) -> str:
    parts = [
        _text(_first(report, "issue", "issue_type", "category")),
        _text(_first(report, "custom_issue")),
        _text(_first(report, "description", "details", "message")),
        _text(_first(report, "location", "city", "area")),
    ]

    return " ".join(part for part in parts if part).strip()


def _parse_datetime(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        result = value

    elif value is None:
        return None

    else:
        try:
            result = pd.to_datetime(value, utc=True).to_pydatetime()
        except Exception:
            return None

    if result.tzinfo is None:
        result = result.replace(tzinfo=timezone.utc)

    return result.astimezone(timezone.utc)


def _coordinates(report: dict) -> tuple[Optional[float], Optional[float]]:
    latitude = _number(
        _first(report, "latitude", "lat")
    )

    longitude = _number(
        _first(report, "longitude", "lng", "lon", "long")
    )

    if latitude is None or longitude is None:
        return None, None

    if not (-90 <= latitude <= 90):
        return None, None

    if not (-180 <= longitude <= 180):
        return None, None

    return latitude, longitude


def _severity_from_report(report: dict) -> int:
    explicit = _number(
        _first(report, "severity", "severity_score", "impact_level")
    )

    if explicit is not None:
        if 1 <= explicit <= 5:
            return int(round(explicit))

        if 0 <= explicit <= 100:
            return max(1, min(5, round(explicit / 20)))

    issue = _normalize_issue(
        _first(report, "issue", "issue_type", "category")
    ).lower()

    base = DEFAULT_SEVERITY.get(issue, 2)

    description = _text(
        _first(report, "description", "details")
    ).lower()

    for keyword, score in SEVERITY_KEYWORDS.items():
        if re.search(r"\b" + re.escape(keyword) + r"\b", description):
            base = max(base, score)

    return max(1, min(5, base))


def _confidence_label(value: float) -> str:
    if value >= 0.80:
        return "High"

    if value >= 0.60:
        return "Moderate"

    return "Low"


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_reports(reports: list[dict]) -> pd.DataFrame:
    """
    Convert backend report dictionaries into a normalized DataFrame.

    Does not modify the original report objects.
    """

    if not isinstance(reports, list):
        raise TypeError("reports must be a list of dictionaries")

    rows = []

    for report in reports[:MAX_TRAINING_RECORDS]:

        if not isinstance(report, dict):
            continue

        latitude, longitude = _coordinates(report)

        created_at = _parse_datetime(
            _first(
                report,
                "created_at",
                "created",
                "timestamp",
                "submitted_at",
            )
        )

        issue = _normalize_issue(
            _first(report, "issue", "issue_type", "category")
        )

        description = _text(
            _first(report, "description", "details", "message")
        )

        location = _text(
            _first(report, "location", "city", "area")
        )

        review_status = _text(
            _first(report, "review_status", "status")
        )

        rows.append({
            "issue": issue,
            "description": description,
            "location": location,
            "text": _report_text(report),
            "latitude": latitude,
            "longitude": longitude,
            "created_at": created_at,
            "severity": _severity_from_report(report),
            "review_status": review_status,
        })

    return pd.DataFrame(rows)


# ============================================================
# MACHINE LEARNING — ISSUE CLASSIFICATION
# ============================================================

def _build_classifier() -> Pipeline:
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=1,
                strip_accents="unicode",
                sublinear_tf=True,
                stop_words="english",
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def train_issue_classifier(
    reports: list[dict],
    force: bool = False,
) -> dict:
    """
    Train a text classifier using historical report issue labels.

    Training requires sufficient real labeled reports.
    """

    global _MODEL
    global _MODEL_CLASSES
    global _MODEL_METRICS
    global _MODEL_TRAINING_SIZE

    frame = prepare_reports(reports)

    if frame.empty:
        return {
            "success": False,
            "status": "insufficient_data",
            "message": "No usable environmental reports are available.",
        }

    frame = frame[
        (frame["text"].str.len() > 2)
        & (frame["issue"] != "Unknown")
    ].copy()

    if len(frame) < MIN_CLASSIFICATION_RECORDS:
        return {
            "success": False,
            "status": "insufficient_data",
            "records_available": len(frame),
            "records_required": MIN_CLASSIFICATION_RECORDS,
            "message": "More labeled reports are needed before training.",
        }

    counts = frame["issue"].value_counts()

    eligible = counts[
        counts >= MIN_RECORDS_PER_CLASS
    ].index.tolist()

    frame = frame[
        frame["issue"].isin(eligible)
    ].copy()

    if len(eligible) < 2:
        return {
            "success": False,
            "status": "insufficient_classes",
            "classes_available": len(eligible),
            "message": "At least two sufficiently represented issue categories are required.",
        }

    if len(frame) < MIN_CLASSIFICATION_RECORDS:
        return {
            "success": False,
            "status": "insufficient_data",
            "message": "Not enough labeled reports remain after class validation.",
        }

    with LOCK:

        if (
            _MODEL is not None
            and not force
            and _MODEL_TRAINING_SIZE == len(frame)
        ):
            return {
                "success": True,
                "status": "already_trained",
                "training_records": _MODEL_TRAINING_SIZE,
                "classes": _MODEL_CLASSES,
                "metrics": _MODEL_METRICS,
            }

        X = frame["text"].astype(str)
        y = frame["issue"].astype(str)

        model = _build_classifier()

        minimum_class_size = int(
            y.value_counts().min()
        )

        folds = min(5, minimum_class_size)

        cv_accuracy = None
        cv_f1 = None

        if folds >= 2:
            try:
                splitter = StratifiedKFold(
                    n_splits=folds,
                    shuffle=True,
                    random_state=42,
                )

                accuracy_scores = cross_val_score(
                    model,
                    X,
                    y,
                    cv=splitter,
                    scoring="accuracy",
                )

                f1_scores = cross_val_score(
                    model,
                    X,
                    y,
                    cv=splitter,
                    scoring="f1_macro",
                )

                cv_accuracy = round(
                    float(np.mean(accuracy_scores)), 4
                )

                cv_f1 = round(
                    float(np.mean(f1_scores)), 4
                )

            except Exception as exc:
                logging.warning(
                    "Cross-validation unavailable: %s",
                    exc,
                )

        try:
            model.fit(X, y)

        except Exception as exc:
            logging.exception("ML model training failed")

            return {
                "success": False,
                "status": "training_error",
                "message": str(exc)[:300],
            }

        _MODEL = model
        _MODEL_CLASSES = sorted(y.unique().tolist())
        _MODEL_TRAINING_SIZE = len(frame)

        _MODEL_METRICS = {
            "cross_validation_accuracy": cv_accuracy,
            "cross_validation_macro_f1": cv_f1,
            "cross_validation_folds": folds if folds >= 2 else None,
            "training_records": len(frame),
            "number_of_classes": len(_MODEL_CLASSES),
            "class_distribution": {
                str(key): int(value)
                for key, value in y.value_counts().items()
            },
        }

    return {
        "success": True,
        "status": "trained",
        "model": "TF-IDF + Logistic Regression",
        "training_records": len(frame),
        "classes": _MODEL_CLASSES,
        "metrics": _MODEL_METRICS,
        "message": "Model trained using historical environmental reports.",
    }


def predict_issue(description: str) -> dict:
    """
    Predict an environmental report category.

    Returns an explicit unavailable status if no trained model exists.
    """

    description = _text(description)

    if len(description) < 3:
        return {
            "success": False,
            "status": "invalid_input",
            "message": "A longer description is required.",
        }

    with LOCK:
        model = _MODEL

    if model is None:
        return {
            "success": False,
            "status": "model_not_trained",
            "message": "Train the classifier using historical reports first.",
        }

    try:
        probabilities = model.predict_proba([description])[0]

        classes = model.classes_

        ranked = sorted(
            zip(classes, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )

        predicted_class = str(ranked[0][0])
        confidence = float(ranked[0][1])

        return {
            "success": True,
            "status": "prediction_available",
            "predicted_issue": predicted_class,
            "confidence": round(confidence, 4),
            "confidence_level": _confidence_label(confidence),
            "alternatives": [
                {
                    "issue": str(label),
                    "probability": round(float(probability), 4),
                }
                for label, probability in ranked[:3]
            ],
            "warning": (
                "Model confidence is not proof of environmental "
                "hazard severity or ground-truth accuracy."
            ),
        }

    except Exception:
        logging.exception("Issue prediction failed")

        return {
            "success": False,
            "status": "prediction_error",
            "message": "The classification model could not process this input.",
        }


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_issue_classifier(
    reports: list[dict],
) -> dict:
    """
    Evaluate the currently trained classifier on supplied labeled reports.

    This is an in-sample diagnostic when the same historical reports
    were used for training. Cross-validation metrics are preferable.
    """

    with LOCK:
        model = _MODEL

    if model is None:
        return {
            "success": False,
            "status": "model_not_trained",
        }

    frame = prepare_reports(reports)

    frame = frame[
        (frame["text"].str.len() > 2)
        & frame["issue"].isin(_MODEL_CLASSES)
    ].copy()

    if len(frame) < 2:
        return {
            "success": False,
            "status": "insufficient_evaluation_data",
        }

    try:
        X = frame["text"].astype(str)
        y_true = frame["issue"].astype(str)

        y_pred = model.predict(X)

        labels = sorted(
            set(y_true.tolist()) | set(y_pred.tolist())
        )

        return {
            "success": True,
            "status": "evaluated",
            "evaluation_type": "in_sample_diagnostic",
            "records_evaluated": len(frame),
            "accuracy": round(
                float(accuracy_score(y_true, y_pred)), 4
            ),
            "macro_f1": round(
                float(f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )), 4
            ),
            "confusion_matrix": confusion_matrix(
                y_true,
                y_pred,
                labels=labels,
            ).tolist(),
            "classification_report": classification_report(
                y_true,
                y_pred,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
            "warning": (
                "In-sample results may overestimate real-world "
                "performance. Use independent test data for validation."
            ),
        }

    except Exception:
        logging.exception("Model evaluation failed")

        return {
            "success": False,
            "status": "evaluation_error",
        }


# ============================================================
# HISTORICAL PATTERN ANALYSIS
# ============================================================

def analyze_historical_patterns(
    reports: list[dict],
) -> dict:
    frame = prepare_reports(reports)

    if frame.empty:
        return {
            "success": True,
            "status": "no_data",
            "total_reports": 0,
            "patterns": [],
        }

    issue_counts = frame["issue"].value_counts()

    location_counts = frame[
        frame["location"].str.len() > 0
    ]["location"].value_counts()

    patterns = []

    for issue, count in issue_counts.items():

        subset = frame[
            frame["issue"] == issue
        ]

        common_locations = (
            subset[
                subset["location"].str.len() > 0
            ]["location"]
            .value_counts()
            .head(5)
        )

        patterns.append({
            "issue": str(issue),
            "report_count": int(count),
            "share_percent": round(
                float(count / len(frame) * 100), 2
            ),
            "average_severity": round(
                float(subset["severity"].mean()), 2
            ),
            "top_locations": [
                {
                    "location": str(location),
                    "reports": int(number),
                }
                for location, number in common_locations.items()
            ],
        })

    dated = frame.dropna(
        subset=["created_at"]
    ).copy()

    monthly_patterns = []

    if not dated.empty:

        dated["month"] = dated[
            "created_at"
        ].dt.strftime("%Y-%m")

        monthly = (
            dated.groupby(["month", "issue"])
            .size()
            .reset_index(name="reports")
            .sort_values(["month", "reports"], ascending=[True, False])
        )

        monthly_patterns = [
            {
                "month": str(row.month),
                "issue": str(row.issue),
                "reports": int(row.reports),
            }
            for row in monthly.itertuples(index=False)
        ]

    return {
        "success": True,
        "status": "analyzed",
        "total_reports": len(frame),
        "unique_locations": int(
            frame["location"].replace("", np.nan).nunique()
        ),
        "issue_distribution": [
            {
                "issue": str(issue),
                "reports": int(count),
            }
            for issue, count in issue_counts.items()
        ],
        "location_distribution": [
            {
                "location": str(location),
                "reports": int(count),
            }
            for location, count in location_counts.head(10).items()
        ],
        "patterns": patterns,
        "monthly_patterns": monthly_patterns,
        "interpretation": (
            "These are patterns in submitted reports, not verified "
            "measurements of environmental conditions."
        ),
    }


# ============================================================
# GEOGRAPHIC CLUSTERING
# ============================================================

def analyze_geographic_hotspots(
    reports: list[dict],
    radius_km: float = 1.0,
) -> dict:
    """
    Cluster report coordinates using DBSCAN and haversine distance.

    radius_km controls the neighborhood radius.
    """

    if not 0.1 <= radius_km <= 20:
        raise ValueError("radius_km must be between 0.1 and 20.")

    frame = prepare_reports(reports)

    if frame.empty:
        return {
            "success": True,
            "status": "no_data",
            "hotspots": [],
        }

    geo = frame.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    if len(geo) < 2:
        return {
            "success": True,
            "status": "insufficient_coordinates",
            "coordinate_records": len(geo),
            "hotspots": [],
        }

    coordinates = np.radians(
        geo[["latitude", "longitude"]].to_numpy()
    )

    earth_radius_km = 6371.0088

    model = DBSCAN(
        eps=radius_km / earth_radius_km,
        min_samples=2,
        metric="haversine",
        algorithm="ball_tree",
    )

    labels = model.fit_predict(coordinates)

    geo["cluster"] = labels

    hotspots = []

    for cluster_id in sorted(set(labels)):

        if cluster_id == -1:
            continue

        group = geo[
            geo["cluster"] == cluster_id
        ]

        issue_counts = group[
            "issue"
        ].value_counts()

        hotspots.append({
            "cluster_id": int(cluster_id),
            "report_count": len(group),
            "center": {
                "latitude": round(
                    float(group["latitude"].mean()), 6
                ),
                "longitude": round(
                    float(group["longitude"].mean()), 6
                ),
            },
            "average_severity": round(
                float(group["severity"].mean()), 2
            ),
            "issues": [
                {
                    "issue": str(issue),
                    "reports": int(count),
                }
                for issue, count in issue_counts.items()
            ],
        })

    hotspots.sort(
        key=lambda item: item["report_count"],
        reverse=True,
    )

    return {
        "success": True,
        "status": "analyzed",
        "coordinate_records": len(geo),
        "cluster_count": len(hotspots),
        "noise_records": int(
            np.sum(labels == -1)
        ),
        "radius_km": radius_km,
        "hotspots": hotspots,
        "warning": (
            "Clusters show geographic concentrations of submitted "
            "reports, not confirmed environmental hazard zones."
        ),
    }


# ============================================================
# ANOMALY DETECTION
# ============================================================

def detect_report_anomalies(
    reports: list[dict],
    contamination: float = 0.10,
) -> dict:
    """
    Detect unusual report patterns using Isolation Forest.

    Features:
    - Latitude
    - Longitude
    - Severity
    - Issue frequency
    - Submission hour
    - Submission weekday

    This detects unusual records, not fraud or confirmed hazards.
    """

    if not 0.01 <= contamination <= 0.30:
        raise ValueError(
            "contamination must be between 0.01 and 0.30."
        )

    frame = prepare_reports(reports)

    if len(frame) < MIN_ANOMALY_RECORDS:
        return {
            "success": False,
            "status": "insufficient_data",
            "records_available": len(frame),
            "records_required": MIN_ANOMALY_RECORDS,
            "message": "More reports are required for anomaly detection.",
        }

    issue_frequency = frame[
        "issue"
    ].map(
        frame["issue"].value_counts()
    )

    hour_values = []
    weekday_values = []

    for created_at in frame["created_at"]:

        if created_at is None:
            hour_values.append(-1)
            weekday_values.append(-1)

        else:
            hour_values.append(created_at.hour)
            weekday_values.append(created_at.weekday())

    features = pd.DataFrame({
        "latitude": frame["latitude"].fillna(0),
        "longitude": frame["longitude"].fillna(0),
        "severity": frame["severity"],
        "issue_frequency": issue_frequency,
        "hour": hour_values,
        "weekday": weekday_values,
    })

    try:
        model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42,
        )

        predictions = model.fit_predict(features)

        scores = model.decision_function(features)

        anomalies = []

        for index, prediction in enumerate(predictions):

            if prediction != -1:
                continue

            row = frame.iloc[index]

            anomalies.append({
                "record_index": int(index),
                "issue": row["issue"],
                "location": row["location"],
                "anomaly_score": round(
                    float(scores[index]), 5
                ),
                "severity": int(row["severity"]),
                "created_at": (
                    row["created_at"].isoformat()
                    if row["created_at"] is not None
                    else None
                ),
            })

        anomalies.sort(
            key=lambda item: item["anomaly_score"]
        )

        return {
            "success": True,
            "status": "analyzed",
            "algorithm": "Isolation Forest",
            "records_analyzed": len(frame),
            "anomaly_count": len(anomalies),
            "anomaly_percentage": round(
                len(anomalies) / len(frame) * 100, 2
            ),
            "anomalies": anomalies[:100],
            "warning": (
                "Anomalies are statistically unusual submissions. "
                "They are not automatically dangerous, false, or verified."
            ),
        }

    except Exception:
        logging.exception("Anomaly detection failed")

        return {
            "success": False,
            "status": "analysis_error",
        }


# ============================================================
# ENVIRONMENTAL RISK INDICATORS
# ============================================================

def calculate_risk_indicators(
    reports: list[dict],
) -> dict:
    """
    Generate transparent, explainable report-based indicators.

    Score is NOT a scientifically validated hazard probability.
    """

    frame = prepare_reports(reports)

    if frame.empty:
        return {
            "success": True,
            "status": "no_data",
            "risk_score": 0,
            "risk_level": "Insufficient Data",
            "components": {},
        }

    total = len(frame)

    issue_counts = frame[
        "issue"
    ].value_counts()

    severity_mean = float(
        frame["severity"].mean()
    )

    pending_count = int(
        frame["review_status"]
        .str.lower()
        .isin(["pending", "needs follow-up", "needs_followup"])
        .sum()
    )

    recent_count = 0

    now = datetime.now(timezone.utc)

    for created_at in frame["created_at"]:

        if created_at is None:
            continue

        age_days = (
            now - created_at
        ).total_seconds() / 86400

        if 0 <= age_days <= 7:
            recent_count += 1

    severity_component = (
        severity_mean / 5
    ) * 100

    volume_component = min(
        100,
        (math.log1p(total) / math.log1p(100)) * 100,
    )

    recent_component = min(
        100,
        recent_count / max(total, 1) * 100,
    )

    pending_component = (
        pending_count / max(total, 1)
    ) * 100

    score = (
        severity_component * 0.40
        + volume_component * 0.25
        + recent_component * 0.20
        + pending_component * 0.15
    )

    score = round(
        max(0, min(100, score)), 2
    )

    if total < 5:
        level = "Insufficient Data"

    elif score >= 75:
        level = "High"

    elif score >= 50:
        level = "Elevated"

    elif score >= 25:
        level = "Moderate"

    else:
        level = "Low"

    return {
        "success": True,
        "status": "calculated",
        "risk_score": score,
        "risk_level": level,
        "records_analyzed": total,
        "components": {
            "severity_indicator": round(
                severity_component, 2
            ),
            "report_volume_indicator": round(
                volume_component, 2
            ),
            "recent_activity_indicator": round(
                recent_component, 2
            ),
            "pending_review_indicator": round(
                pending_component, 2
            ),
        },
        "issue_distribution": {
            str(issue): int(count)
            for issue, count in issue_counts.items()
        },
        "methodology": {
            "severity_weight": 0.40,
            "volume_weight": 0.25,
            "recent_activity_weight": 0.20,
            "pending_review_weight": 0.15,
        },
        "warning": (
            "This is a report-based prioritization indicator, "
            "not a probability of environmental danger. "
            "It must not replace official environmental measurements."
        ),
    }


# ============================================================
# COMPLETE PHASE 1 ANALYSIS
# ============================================================

def run_ml_analysis(
    reports: list[dict],
    include_anomalies: bool = True,
    include_geographic: bool = True,
    radius_km: float = 1.0,
) -> dict:
    """
    Run the complete Phase 1 analysis.

    This function does not automatically retrain the classifier.
    Training is explicitly controlled through train_issue_classifier().
    """

    frame = prepare_reports(reports)

    if frame.empty:
        return {
            "success": True,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": "no_data",
            "message": "No environmental reports are available.",
        }

    result = {
        "success": True,
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "status": "analysis_complete",
        "records_analyzed": len(frame),
        "historical_patterns": analyze_historical_patterns(reports),
        "risk_indicators": calculate_risk_indicators(reports),
    }

    if include_geographic:
        result["geographic_analysis"] = (
            analyze_geographic_hotspots(
                reports,
                radius_km=radius_km,
            )
        )

    if include_anomalies:
        result["anomaly_detection"] = (
            detect_report_anomalies(reports)
        )

    with LOCK:
        model_ready = _MODEL is not None
        metrics = dict(_MODEL_METRICS)

    result["classification_model"] = {
        "available": model_ready,
        "metrics": metrics if model_ready else None,
        "message": (
            "Trained classification model available."
            if model_ready
            else "Classifier requires sufficient labeled historical reports."
        ),
    }

    result["limitations"] = [
        "Analysis is based on submitted reports.",
        "Submitted reports may be incomplete or inaccurate.",
        "Risk indicators are not validated hazard probabilities.",
        "Geographic clusters are not official danger zones.",
        "Anomaly detection does not establish fraud or environmental danger.",
    ]

    return result


# ============================================================
# ENGINE STATUS
# ============================================================

def get_ml_engine_status() -> dict:
    with LOCK:

        return {
            "success": True,
            "engine": ENGINE_NAME,
            "version": ENGINE_VERSION,
            "status": "ready",
            "capabilities": [
                "Environmental issue classification",
                "Historical pattern analysis",
                "Geographic hotspot clustering",
                "Temporal trend analysis",
                "Anomaly detection",
                "Report-based risk indicators",
                "Model evaluation",
            ],
            "classifier": {
                "trained": _MODEL is not None,
                "training_records": _MODEL_TRAINING_SIZE,
                "classes": list(_MODEL_CLASSES),
                "metrics": dict(_MODEL_METRICS),
            },
            "dependencies": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
        }


# ============================================================
# PUBLIC API
# ============================================================

__all__ = [
    "ENGINE_NAME",
    "ENGINE_VERSION",
    "prepare_reports",
    "train_issue_classifier",
    "predict_issue",
    "evaluate_issue_classifier",
    "analyze_historical_patterns",
    "analyze_geographic_hotspots",
    "detect_report_anomalies",
    "calculate_risk_indicators",
    "run_ml_analysis",
    "get_ml_engine_status",
]
