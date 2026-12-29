import os
import json
import math
import time
import uuid
import hmac
import re
import smtplib
import threading
import warnings
import base64
import hashlib

from io import BytesIO
from datetime import datetime, timezone
from email.message import EmailMessage
from urllib.parse import (
    urlencode,
    quote,
    urlsplit,
    urlunsplit,
    unquote,
)
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import psycopg
from psycopg.rows import dict_row

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    UploadFile,
    File,
    Form,
    BackgroundTasks,
    Request as FastAPIRequest,
    Header,
    Depends,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator
from PIL import Image, ImageFile, UnidentifiedImageError
from dotenv import load_dotenv

# Phase 1 ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â NEXUS AI Machine Learning Engine
try:
    from ml_engine import (
        get_ml_engine_status,
        train_issue_classifier,
        predict_issue,
        evaluate_issue_classifier,
        analyze_historical_patterns,
        analyze_geographic_hotspots,
        detect_report_anomalies,
        calculate_risk_indicators,
        run_ml_analysis,
    )
except ImportError:
    from backend.ml_engine import (
        get_ml_engine_status,
        train_issue_classifier,
        predict_issue,
        evaluate_issue_classifier,
        analyze_historical_patterns,
        analyze_geographic_hotspots,
        detect_report_anomalies,
        calculate_risk_indicators,
        run_ml_analysis,
    )


# Phase 3.1 Ã¢â‚¬â€ Intelligent report validation and environmental risk outlook
try:
    from validation_engine import build_validation_result, ENGINE_VERSION as VALIDATION_ENGINE_VERSION
    from prediction_engine import build_risk_outlook, ENGINE_VERSION as PREDICTION_ENGINE_VERSION
except ImportError:
    from backend.validation_engine import build_validation_result, ENGINE_VERSION as VALIDATION_ENGINE_VERSION
    from backend.prediction_engine import build_risk_outlook, ENGINE_VERSION as PREDICTION_ENGINE_VERSION


load_dotenv(dotenv_path=__file__.replace("main.py", ".env"))


# ============================================================
# CONFIGURATION
# ============================================================

APP_VERSION = "11.2.0"

_raw_database_url = os.getenv("DATABASE_URL", "").strip()

if _raw_database_url:
    _parsed_database_url = urlsplit(_raw_database_url)

    _clean_database_path = quote(
        unquote(_parsed_database_url.path).strip(),
        safe="/",
    )

    DATABASE_URL = urlunsplit(
        _parsed_database_url._replace(
            path=_clean_database_path
        )
    )
else:
    DATABASE_URL = ""


SUPABASE_URL = os.getenv(
    "SUPABASE_URL", ""
).strip().rstrip("/")

SUPABASE_SERVICE_ROLE_KEY = os.getenv(
    "SUPABASE_SERVICE_ROLE_KEY", ""
).strip()

SUPABASE_STORAGE_BUCKET = os.getenv(
    "SUPABASE_STORAGE_BUCKET",
    "nexus-reports",
).strip()


ADMIN_API_TOKEN = os.getenv(
    "ADMIN_API_TOKEN", ""
).strip()


# Gemini configuration

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY", ""
).strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
).strip()

GEMINI_API_BASE = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
)

GEMINI_TIMEOUT = 45
GEMINI_MAX_OUTPUT_TOKENS = 1800


# Email configuration ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Resend HTTPS API

RESEND_API_KEY = os.getenv("RESEND_API_KEY", "").strip()
RESEND_FROM_EMAIL = os.getenv(
    "RESEND_FROM_EMAIL",
    "NEXUS AI <onboarding@resend.dev>",
).strip()
RESEND_API_URL = "https://api.resend.com/emails"
RESEND_TIMEOUT = 20

# Legacy SMTP settings are retained for compatibility, but email delivery
# now uses Resend over HTTPS.
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
try:
    SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
except (TypeError, ValueError):
    SMTP_PORT = 587
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_FROM_EMAIL = os.getenv("SMTP_FROM_EMAIL", "").strip()
SMTP_FROM_NAME = os.getenv("SMTP_FROM_NAME", "NEXUS AI").strip()
SMTP_USE_TLS = (
    os.getenv("SMTP_USE_TLS", "true").strip().lower()
    in {"true", "1", "yes", "on"}
)


# Image configuration

MAX_IMAGE_SIZE = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_STORED_IMAGE_SIZE = MAX_IMAGE_SIZE

ALLOWED_IMAGE_FORMATS = {
    "JPEG",
    "PNG",
    "WEBP",
}

IMAGE_CONTENT_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

IMAGE_EXTENSIONS = {
    "JPEG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}


# Report configuration

ALLOWED_STATUSES = {
    "Pending",
    "Reviewed",
    "Needs follow-up",
    "Verified",
    "Rejected",
}


# External providers

ROAD_ENDPOINTS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://ovp.dresel.systems/api-as/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

CLIMATE_PROVIDER_URL = (
    "https://api.open-meteo.com/v1/forecast"
)


LOCATION_ALIASES = {
    "america": "United States",
    "american": "United States",
    "usa": "United States",
    "us": "United States",
    "u.s.a.": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "britain": "United Kingdom",
    "great britain": "United Kingdom",
}


# Runtime controls

GEOCODE_LOCK = threading.Lock()
LAST_GEOCODE_TIME = 0.0

CLIMATE_LOCK = threading.Lock()
CLIMATE_LAST_REQUEST = 0.0
CLIMATE_COOLDOWN_UNTIL = 0.0

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
ImageFile.LOAD_TRUNCATED_IMAGES = False


# ============================================================
# DATABASE CONNECTION
# ============================================================

def get_connection():
    if not DATABASE_URL:
        raise RuntimeError(
            "DATABASE_URL environment variable is missing"
        )

    return psycopg.connect(
        DATABASE_URL,
        row_factory=dict_row,
        connect_timeout=15,
    )


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="NEXUS AI Environmental Intelligence API",
    description=(
        "Community environmental reporting, geographic intelligence, "
        "Gemini-powered environmental analysis, image understanding, "
        "climate data and infrastructure mapping."
    ),
    version=APP_VERSION,
)


allowed_origins = [
    item.strip().rstrip("/")
    for item in os.getenv(
        "CORS_ORIGINS", "*"
    ).split(",")
    if item.strip()
]


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=False,
    allow_methods=[
        "GET",
        "POST",
        "PATCH",
        "OPTIONS",
    ],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-Admin-Token",
    ],
)


@app.middleware("http")
async def security_headers(request: FastAPIRequest, call_next):
    response = await call_next(request)

    response.headers["X-Content-Type-Options"] = "nosniff"

    response.headers["Referrer-Policy"] = (
        "strict-origin-when-cross-origin"
    )

    response.headers["X-Frame-Options"] = "DENY"

    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=(self)"
    )

    return response


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database():
    """
    Additive database initialization.

    Existing reports, history and stored records are preserved.
    No existing table is dropped or truncated.
    """

    statements = [
        """
        CREATE TABLE IF NOT EXISTS reports (
            id BIGSERIAL PRIMARY KEY,
            issue TEXT NOT NULL,
            location TEXT NOT NULL,
            submitted_at TIMESTAMPTZ DEFAULT NOW(),
            review_status TEXT DEFAULT 'Pending',
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION
        )
        """,

        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS description TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS image_url TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS image_path TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS image_mime_type TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS source TEXT DEFAULT 'Community'",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS reviewed_by TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS verification_note TEXT",
        "ALTER TABLE reports ADD COLUMN IF NOT EXISTS reporter_email TEXT",

        """
        CREATE TABLE IF NOT EXISTS location_cache (
            location TEXT PRIMARY KEY,
            latitude DOUBLE PRECISION,
            longitude DOUBLE PRECISION,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        )
        """,

        """
        CREATE TABLE IF NOT EXISTS road_data_cache (
            cache_key TEXT PRIMARY KEY,
            payload JSONB NOT NULL,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        )
        """,

        """
        CREATE TABLE IF NOT EXISTS climate_data_cache (
            cache_key TEXT PRIMARY KEY,
            payload JSONB NOT NULL,
            updated_at TIMESTAMPTZ DEFAULT NOW()
        )
        """,

        """
        CREATE TABLE IF NOT EXISTS report_events (
            id BIGSERIAL PRIMARY KEY,
            report_id BIGINT NOT NULL,
            event_type TEXT NOT NULL,
            event_note TEXT,
            actor TEXT DEFAULT 'System',
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
        """,

        "CREATE INDEX IF NOT EXISTS idx_reports_submitted_at ON reports (submitted_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_reports_location ON reports (location)",
        "CREATE INDEX IF NOT EXISTS idx_reports_coordinates ON reports (latitude, longitude)",
        "CREATE INDEX IF NOT EXISTS idx_reports_status ON reports (review_status)",
        "CREATE INDEX IF NOT EXISTS idx_report_events_report ON report_events (report_id, created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_reports_issue ON reports (issue)",
        "CREATE INDEX IF NOT EXISTS idx_reports_location_normalized ON reports (LOWER(TRIM(location)))",
        "CREATE INDEX IF NOT EXISTS idx_reports_issue_normalized ON reports (LOWER(TRIM(issue)))",
    ]

    with get_connection() as conn:
        with conn.cursor() as cur:
            for statement in statements:
                cur.execute(statement)


@app.on_event("startup")
def startup():
    initialize_database()


# ============================================================
# DATA MODELS
# ============================================================

class ReportInput(BaseModel):
    issue: str = Field(min_length=2, max_length=120)
    location: str = Field(min_length=2, max_length=250)
    description: str = Field(default="", max_length=3000)
    custom_issue: str = Field(default="", max_length=120)
    reporter_email: str = Field(default="", max_length=254)

    @field_validator("issue", "location")
    @classmethod
    def validate_required_text(cls, value):
        value = " ".join(value.strip().split())

        if len(value) < 2:
            raise ValueError(
                "This field must contain at least 2 characters"
            )

        return value

    @field_validator("description", "custom_issue")
    @classmethod
    def clean_text_fields(cls, value):
        return " ".join(value.strip().split())

    @field_validator("reporter_email")
    @classmethod
    def validate_reporter_email(cls, value):
        value = value.strip()

        if value and not valid_email_address(value):
            raise ValueError(
                "Please provide a valid email address"
            )

        return value


class StatusInput(BaseModel):
    review_status: str = Field(
        min_length=3,
        max_length=40,
    )

    reviewed_by: str = Field(
        default="Administrator",
        max_length=120,
    )

    note: str = Field(
        default="",
        max_length=1000,
    )

    @field_validator("reviewed_by", "note")
    @classmethod
    def clean_optional_text(cls, value):
        return value.strip()


class AIAnalysisInput(BaseModel):
    question: str = Field(
        default=(
            "Analyse the current environmental reporting situation."
        ),
        min_length=5,
        max_length=1500,
    )

    location: str = Field(
        default="",
        max_length=250,
    )

    issue: str = Field(
        default="",
        max_length=120,
    )

    report_limit: int = Field(
        default=40,
        ge=1,
        le=100,
    )

    @field_validator("question", "location", "issue")
    @classmethod
    def clean_ai_text(cls, value):
        return value.strip()


class MLClassificationInput(BaseModel):
    description: str = Field(min_length=5, max_length=3000)

    @field_validator("description")
    @classmethod
    def clean_description(cls, value):
        return " ".join(value.strip().split())

class AIComplaintInput(BaseModel):
    description: str = Field(
        min_length=10,
        max_length=3000,
    )

    location: str = Field(
        default="",
        max_length=250,
    )

    selected_issue: str = Field(
        default="",
        max_length=120,
    )

    @field_validator(
        "description",
        "location",
        "selected_issue",
    )
    @classmethod
    def clean_complaint_fields(cls, value):
        return " ".join(value.strip().split())

# ============================================================
# GENERAL HELPERS
# ============================================================

def valid_email_address(value):
    if not value:
        return True

    value = value.strip()

    if len(value) > 254:
        return False

    return bool(
        re.fullmatch(
            r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
            r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+",
            value,
        )
    )


def resolve_issue(issue, custom_issue=""):
    selected = " ".join(
        (issue or "").strip().split()
    )

    custom = " ".join(
        (custom_issue or "").strip().split()
    )

    if selected.casefold() == "other":
        if len(custom) < 2:
            raise HTTPException(
                400,
                "Please specify the environmental issue",
            )

        if len(custom) > 120:
            raise HTTPException(
                400,
                "Custom issue must be 120 characters or fewer",
            )

        return custom

    return selected


def normalize_location(location: str) -> str:
    cleaned = " ".join(
        location.strip().split()
    )

    if not cleaned:
        return ""

    alias = LOCATION_ALIASES.get(
        cleaned.casefold()
    )

    if alias:
        return alias

    return cleaned.title()


def normalize_group_key(value: str) -> str:
    return " ".join(
        (value or "").strip().casefold().split()
    )


def display_group_name(value: str) -> str:
    cleaned = " ".join(
        (value or "").strip().split()
    )

    return cleaned.title() if cleaned else "Unknown"


def safe_float(value):
    try:
        result = float(value)

        return (
            result
            if math.isfinite(result)
            else None
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
    ):
        return None


def validate_coordinates(latitude, longitude):
    if latitude is None or longitude is None:
        raise HTTPException(
            400,
            "Coordinates are required",
        )

    if not (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    ):
        raise HTTPException(
            400,
            "Invalid geographic coordinates",
        )


def safe_datetime(value):
    if not value:
        return None

    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )

        except ValueError:
            return None

    if not isinstance(value, datetime):
        return None

    if value.tzinfo is None:
        value = value.replace(
            tzinfo=timezone.utc
        )

    return value


def add_event(
    cursor,
    report_id,
    event_type,
    note="",
    actor="System",
):
    cursor.execute(
        """
        INSERT INTO report_events
        (
            report_id,
            event_type,
            event_note,
            actor
        )
        VALUES (%s, %s, %s, %s)
        """,
        (
            report_id,
            event_type,
            note,
            actor,
        ),
    )


def record_event(
    report_id,
    event_type,
    note="",
    actor="System",
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            add_event(
                cur,
                report_id,
                event_type,
                note,
                actor,
            )


def json_safe(value):
    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, dict):
        return {
            key: json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            json_safe(item)
            for item in value
        ]

    return value


# ============================================================
# ADMIN AUTHENTICATION
# ============================================================

def require_admin(
    x_admin_token: str = Header(
        default="",
        alias="X-Admin-Token",
    ),
):
    if not ADMIN_API_TOKEN:
        raise HTTPException(
            503,
            "Administrator authentication is not configured",
        )

    if not x_admin_token or not hmac.compare_digest(
        x_admin_token,
        ADMIN_API_TOKEN,
    ):
        raise HTTPException(
            401,
            "Valid administrator authentication is required",
        )

    return True


# ============================================================
# GEMINI AI ENGINE
# ============================================================

def gemini_configured():
    return bool(
        GEMINI_API_KEY
        and GEMINI_MODEL
    )


def call_gemini(
    contents,
    temperature=0.3,
    max_tokens=None,
):
    if len(contents) > 4:
        raise HTTPException(
            400,
            "Too many Gemini content parts",
        )

    for part in contents:
        if not isinstance(part, dict):
            raise HTTPException(
                400,
                "Invalid Gemini content part",
            )

        if (
            "text" in part
            and (
                not isinstance(part["text"], str)
                or len(part["text"]) > 100000
            )
        ):
            raise HTTPException(
                413,
                "Gemini input text exceeds the allowed size",
            )

    if max_tokens is not None:
        if not isinstance(max_tokens, int) or not 1 <= max_tokens <= 4096:
            raise HTTPException(
                400,
                "Invalid Gemini output token limit",
            )
    """
    Secure Gemini REST integration.

    API key is sent using the x-goog-api-key header
    rather than being exposed in the request URL.
    """

    if not gemini_configured():
        raise HTTPException(
            503,
            (
                "Gemini AI is not configured. "
                "Add GEMINI_API_KEY in Render environment variables."
            ),
        )

    if not isinstance(contents, list) or not contents:
        raise HTTPException(
            400,
            "Invalid Gemini request content",
        )

    model = quote(
        GEMINI_MODEL,
        safe="-._",
    )

    url = (
        f"{GEMINI_API_BASE}{model}:generateContent"
    )

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": contents,
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": (
                max_tokens
                or GEMINI_MAX_OUTPUT_TOKENS
            ),
        },
    }

    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )

    try:
        with urlopen(
            request,
            timeout=GEMINI_TIMEOUT,
        ) as response:
            raw = response.read(
                4 * 1024 * 1024
            )

        data = json.loads(
            raw.decode("utf-8")
        )

        if not isinstance(data, dict):
            raise ValueError(
                "Invalid Gemini response"
            )

        candidates = data.get("candidates", [])

        if not isinstance(candidates, list) or not candidates:
            raise HTTPException(
                502,
                "Gemini returned no usable response",
            )

        finish_reason = candidates[0].get("finishReason")

        if finish_reason == "SAFETY":
            raise HTTPException(
                422,
                "Gemini could not process this request safely",
            )

        if not candidates:
            raise HTTPException(
                502,
                "Gemini returned no usable response",
            )

        parts = (
            candidates[0]
            .get("content", {})
            .get("parts", [])
        )

        answer = "\n".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
        ).strip()

        if not answer:
            raise HTTPException(
                502,
                "Gemini returned an empty response",
            )

        return answer

    except HTTPException:
        raise

    except HTTPError as error:
        details = error.read(
            3000
        ).decode(
            "utf-8",
            errors="replace",
        )

        print(
            "Gemini HTTP error:",
            error.code,
            details,
        )

        if error.code == 400:
            raise HTTPException(
                502,
                (
                    "Gemini rejected the request. "
                    "Check the configured model and request."
                ),
            )

        if error.code in {401, 403}:
            raise HTTPException(
                503,
                "Gemini authentication failed. Check GEMINI_API_KEY.",
            )

        if error.code == 429:
            raise HTTPException(
                429,
                "Gemini usage limit reached. Please try again later.",
            )

        raise HTTPException(
            502,
            "Gemini AI service returned an error",
        )

    except (
        URLError,
        TimeoutError,
        OSError,
        ValueError,
    ) as error:
        print(
            "Gemini connection error:",
            error,
        )

        raise HTTPException(
            503,
            "Gemini AI is temporarily unavailable",
        )

# ============================================================
# PHASE 2 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â DATA QUALITY AND EVIDENCE ENGINE
# ============================================================

AI_CONTEXT_MAX_SCAN = 500

PLACEHOLDER_VALUES = {
    "",
    "string",
    "null",
    "none",
    "undefined",
    "n/a",
    "na",
    "test",
    "testing",
    "example",
    "sample",
    "placeholder",
    "unknown",
    "not provided",
}


def is_placeholder_value(value):
    if value is None:
        return True

    text = " ".join(str(value).strip().casefold().split())

    if text in PLACEHOLDER_VALUES:
        return True

    if re.fullmatch(r"<[^>]+>", text):
        return True

    return False


def is_valid_ai_report(record):
    if not isinstance(record, dict):
        return False

    issue = record.get("issue")
    location = record.get("location")
    description = record.get("description")

    if is_placeholder_value(issue):
        return False

    if is_placeholder_value(location):
        return False

    if description is not None:
        if is_placeholder_value(description):
            return False

    return True


def classify_complaint_evidence(description):
    """
    Deterministic keyword evidence.
    This is a text-based suggestion, not verified diagnosis.
    """

    text = " ".join(
        (description or "").casefold().split()
    )

    rules = {
        "Waterlogging / Flooding": [
            "waterlogging",
            "water logging",
            "flooding",
            "flood",
            "flooded",
            "water accumulated",
            "water accumulation",
            "standing water",
            "stagnant water",
            "rainwater",
            "water on road",
            "road submerged",
            "street submerged",
            "drain overflow",
            "drain overflowing",
            "water overflowing",
        ],
        "Air Pollution": [
            "air pollution",
            "smog",
            "smoke",
            "dust pollution",
            "poor air quality",
            "vehicle emissions",
            "industrial emissions",
            "breathing polluted air",
        ],
        "Waste": [
            "garbage",
            "waste dumping",
            "open dumping",
            "plastic waste",
            "litter",
            "uncollected waste",
            "overflowing garbage",
            "trash accumulation",
        ],
        "Extreme Heat": [
            "extreme heat",
            "heatwave",
            "heat wave",
            "unusually hot",
            "excessive heat",
            "high temperature",
        ],
        "Water Pollution": [
            "water contamination",
            "contaminated water",
            "polluted water",
            "dirty drinking water",
            "sewage in water",
            "chemical discharge",
        ],
        "Noise Pollution": [
            "noise pollution",
            "excessive noise",
            "loud noise",
            "constant loud sound",
            "noise disturbance",
        ],
        "Deforestation": [
            "deforestation",
            "tree cutting",
            "trees being cut",
            "forest clearing",
            "forest destruction",
        ],
    }

    scores = {}

    for category, keywords in rules.items():
        matched = [
            keyword
            for keyword in keywords
            if keyword in text
        ]

        if matched:
            scores[category] = {
                "score": len(matched),
                "evidence": matched,
            }

    if not scores:
        return {
            "category": None,
            "confidence": "low",
            "evidence": [],
            "alternatives": [],
        }

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1]["score"],
        reverse=True,
    )

    best_category, best_data = ranked[0]

    second_score = (
        ranked[1][1]["score"]
        if len(ranked) > 1
        else 0
    )

    if (
        best_data["score"] >= 2
        and best_data["score"] > second_score
    ):
        confidence = "high"
    elif best_data["score"] > second_score:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "category": best_category,
        "confidence": confidence,
        "evidence": best_data["evidence"],
        "alternatives": [
            {
                "category": category,
                "matched_terms": data["evidence"],
            }
            for category, data in ranked[1:]
        ],
    }


def normalise_selected_issue(value):
    if not value:
        return ""

    aliases = {
        "flood": "Waterlogging / Flooding",
        "flooding": "Waterlogging / Flooding",
        "waterlogging": "Waterlogging / Flooding",
        "water logging": "Waterlogging / Flooding",
        "air pollution": "Air Pollution",
        "waste management": "Waste",
        "garbage": "Waste",
        "heatwave": "Extreme Heat",
        "heat wave": "Extreme Heat",
        "water contamination": "Water Pollution",
        "noise": "Noise Pollution",
        "deforestation": "Deforestation",
    }

    cleaned = " ".join(
        str(value).strip().split()
    )

    return aliases.get(
        cleaned.casefold(),
        cleaned,
    )


def enrich_complaint_with_evidence(result, description, selected_issue=""):
    """
    Keep AI interpretation, but use deterministic text evidence
    to prevent unsupported high-confidence classifications.
    """

    if not isinstance(result, dict):
        raise ValueError("Invalid complaint result")

    output = dict(result)

    evidence = classify_complaint_evidence(
        description
    )

    selected = normalise_selected_issue(
        selected_issue
    )

    ai_category = output.get(
        "issue_category",
        "Other / Unclear",
    )

    evidence_category = evidence["category"]

    if evidence_category:
        output["issue_category"] = evidence_category

        output["classification_confidence"] = (
            evidence["confidence"]
        )

        output["classification_evidence"] = (
            evidence["evidence"]
        )

        output["alternative_categories"] = (
            evidence["alternatives"]
        )

        output["classification_method"] = (
            "AI interpretation reconciled with deterministic text evidence"
        )

    else:
        output["classification_confidence"] = "low"
        output["classification_evidence"] = []
        output["classification_method"] = (
            "AI interpretation; deterministic evidence insufficient"
        )

    output["ai_original_category"] = ai_category

    output["selected_issue"] = selected or None

    output["selected_issue_matches_result"] = (
        bool(selected)
        and selected.casefold()
        == str(output.get("issue_category", "")).casefold()
    )

    output["classification_disagreement"] = (
        bool(selected)
        and selected.casefold()
        != str(output.get("issue_category", "")).casefold()
    )

    output["human_review_required"] = True

    return output

# ============================================================
# AI REPORT CONTEXT
# ============================================================

def get_ai_report_context(
    limit=40,
    location="",
    issue="",
    return_diagnostics=False,
):
    """
    Retrieves clean, privacy-safe environmental reports.

    Placeholder records are excluded before sending data to Gemini.
    Existing database records are never modified or deleted.
    """

    limit = max(1, min(int(limit), 100))

    conditions = []
    params = []

    if location.strip():
        conditions.append(
            "LOWER(location) LIKE LOWER(%s)"
        )
        params.append(
            f"%{location.strip()}%"
        )

    if issue.strip():
        conditions.append(
            "LOWER(issue) LIKE LOWER(%s)"
        )
        params.append(
            f"%{issue.strip()}%"
        )

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions
        else ""
    )

    query = f"""
        SELECT
            id,
            issue,
            location,
            description,
            submitted_at,
            review_status,
            latitude,
            longitude,
            source
        FROM reports
        {where_clause}
        ORDER BY submitted_at DESC NULLS LAST, id DESC
        LIMIT %s
    """

    params.append(AI_CONTEXT_MAX_SCAN)

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, tuple(params))
            records = cur.fetchall()

    clean_records = []
    excluded = 0

    for record in records:
        item = dict(record)

        if not is_valid_ai_report(item):
            excluded += 1
            continue

        submitted_at = item.get("submitted_at")

        clean_records.append({
            "id": item.get("id"),
            "issue": " ".join(
                str(item["issue"]).strip().split()
            ),
            "location": normalize_location(
                str(item["location"])
            ),
            "description": (
                str(item.get("description") or "").strip()[:500]
            ),
            "submitted_at": (
                submitted_at.isoformat()
                if submitted_at
                else None
            ),
            "review_status": item.get("review_status"),
            "latitude": safe_float(item.get("latitude")),
            "longitude": safe_float(item.get("longitude")),
            "source": item.get("source"),
        })

        if len(clean_records) >= limit:
            break

    diagnostics = {
        "records_scanned": len(records),
        "valid_records": len(clean_records),
        "placeholder_records_excluded": excluded,
        "records_requested": limit,
        "scan_limit": AI_CONTEXT_MAX_SCAN,
        "filtering_applied": True,
        "database_modified": False,
    }

    if return_diagnostics:
        return clean_records, diagnostics

    return clean_records


# ============================================================
# EMAIL NOTIFICATION SYSTEM - GMAIL SMTP
# ============================================================

EMAIL_NOTIFICATIONS_ENABLED = (
    os.getenv("EMAIL_NOTIFICATIONS_ENABLED", "false")
    .strip()
    .lower()
    == "true"
)


def email_notifications_configured():
    return bool(
        EMAIL_NOTIFICATIONS_ENABLED
        and SMTP_HOST
        and SMTP_PORT
        and SMTP_USERNAME
        and SMTP_PASSWORD
        and SMTP_FROM_EMAIL
    )


def send_notification_email(recipient, subject, body):
    """
    Send an email through Gmail SMTP.
    Email failures must never interrupt report operations.
    """

    if not email_notifications_configured():
        print(
            "Email skipped: Gmail SMTP is not fully configured "
            "or notifications are disabled."
        )
        return False

    if not recipient or not valid_email_address(recipient):
        print("Email skipped: invalid recipient.")
        return False

    try:
        message = EmailMessage()
        message["Subject"] = subject
        message["From"] = (
            f"{SMTP_FROM_NAME} <{SMTP_FROM_EMAIL}>"
        )
        message["To"] = recipient
        message.set_content(body)

        with smtplib.SMTP(
            SMTP_HOST,
            SMTP_PORT,
            timeout=25
        ) as server:

            server.ehlo()

            if SMTP_USE_TLS:
                server.starttls()
                server.ehlo()

            server.login(
                SMTP_USERNAME,
                SMTP_PASSWORD
            )

            server.send_message(message)

        print("Email sent successfully through Gmail SMTP.")
        return True

    except Exception as error:
        print(
            "Gmail SMTP email failed: "
            f"{type(error).__name__}: {error}"
        )
        return False


def send_submission_confirmation(
    recipient,
    report_id,
    issue,
    location
):
    body = f"""
Hello,

Your environmental report has been received by NEXUS AI.

Report ID: {report_id}
Issue: {issue}
Location: {location}
Current status: Pending

Your report is awaiting review.

NEXUS AI
Community-powered Environmental Intelligence

This is an automated notification. Please do not reply.
""".strip()

    return send_notification_email(
        recipient,
        f"NEXUS AI - Report #{report_id} received",
        body,
    )


def send_status_update_notification(
    recipient,
    report_id,
    issue,
    location,
    new_status,
    note=""
):
    body = f"""
Hello,

Your NEXUS AI report has been updated.

Report ID: {report_id}
Issue: {issue}
Location: {location}
New review status: {new_status}

Administrator note:
{note or "No additional note was provided."}

NEXUS AI
Community-powered Environmental Intelligence

This is an automated notification. Please do not reply.
""".strip()

    return send_notification_email(
        recipient,
        f"NEXUS AI - Report #{report_id} status updated",
        body,
    )


# ============================================================
# END OF EMAIL NOTIFICATION SYSTEM
# ============================================================


# ============================================================
# PRIVATE STORAGE
# ============================================================

def image_storage_configured():
    return bool(
        SUPABASE_URL.startswith("https://")
        and SUPABASE_SERVICE_ROLE_KEY
        and SUPABASE_STORAGE_BUCKET
    )


def storage_headers():
    return {
        "apikey": SUPABASE_SERVICE_ROLE_KEY,
        "Authorization": (
            f"Bearer {SUPABASE_SERVICE_ROLE_KEY}"
        ),
    }


def storage_object_url(path):
    encoded_path = quote(
        path,
        safe="/",
    )

    encoded_bucket = quote(
        SUPABASE_STORAGE_BUCKET,
        safe="",
    )

    return (
        f"{SUPABASE_URL}/storage/v1/object/"
        f"{encoded_bucket}/{encoded_path}"
    )


def delete_storage_object(path):
    if not image_storage_configured():
        return False

    if (
        not path
        or not path.startswith("community-reports/")
        or ".." in path.split("/")
    ):
        return False

    request = Request(
        storage_object_url(path),
        headers=storage_headers(),
        method="DELETE",
    )

    try:
        with urlopen(
            request,
            timeout=15,
        ) as response:
            response.read(1024)

        return True

    except Exception as error:
        print(
            "Storage cleanup failed:",
            error,
        )

        return False


def serialize_report(report, request=None):
    result = dict(report)

    result.pop(
        "reporter_email",
        None,
    )

    private_path = result.pop(
        "image_path",
        None,
    )

    if private_path:
        base_url = (
            str(request.base_url).rstrip("/")
            if request
            else ""
        )

        result["image_url"] = (
            f"{base_url}/api/reports/"
            f"{result['id']}/image"
        )

    return json_safe(result)


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_image_content(content):
    if not content:
        raise HTTPException(
            400,
            "Uploaded image is empty",
        )

    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            413,
            "Image must be 8 MB or smaller",
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            with Image.open(
                BytesIO(content)
            ) as img:

                image_format = (
                    img.format or ""
                ).upper()

                if image_format not in ALLOWED_IMAGE_FORMATS:
                    raise HTTPException(
                        415,
                        (
                            "Only JPEG, PNG and WEBP "
                            "images are accepted"
                        ),
                    )

                width, height = img.size

                if (
                    width < 32
                    or height < 32
                    or width > 12000
                    or height > 12000
                    or width * height > MAX_IMAGE_PIXELS
                ):
                    raise HTTPException(
                        400,
                        "Image dimensions are invalid",
                    )

                img.verify()

            with Image.open(
                BytesIO(content)
            ) as img:

                if (
                    img.format or ""
                ).upper() != image_format:
                    raise HTTPException(
                        400,
                        "Image format validation failed",
                    )

                img.load()

        return image_format

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ):
        raise HTTPException(
            400,
            "The uploaded file is not a valid safe image",
        )


# ============================================================
# GEOCODING
# ============================================================

def geocode_location(location):
    global LAST_GEOCODE_TIME

    normalized = normalize_location(location)

    if not normalized:
        return None, None

    cache_key = normalize_group_key(
        normalized
    )

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT latitude, longitude
                    FROM location_cache
                    WHERE location = %s
                    """,
                    (cache_key,),
                )

                cached = cur.fetchone()

        if cached:
            lat = safe_float(
                cached["latitude"]
            )

            lon = safe_float(
                cached["longitude"]
            )

            if lat is not None and lon is not None:
                return lat, lon

    except Exception as error:
        print(
            "Geocoding cache read failed:",
            error,
        )

    with GEOCODE_LOCK:
        wait = 1.1 - (
            time.monotonic() - LAST_GEOCODE_TIME
        )

        if wait > 0:
            time.sleep(wait)

        params = urlencode({
            "q": normalized,
            "format": "json",
            "limit": 1,
        })

        request = Request(
            "https://nominatim.openstreetmap.org/search?"
            + params,
            headers={
                "User-Agent": (
                    "NEXUS-AI-Environmental-Platform/11.1 "
                    "(community environmental reporting)"
                ),
            },
        )

        results = []

        try:
            with urlopen(
                request,
                timeout=15,
            ) as response:

                raw_data = response.read(
                    2 * 1024 * 1024
                )

            results = json.loads(
                raw_data.decode("utf-8")
            )

        except (
            HTTPError,
            URLError,
            TimeoutError,
            ValueError,
            OSError,
        ) as error:

            print(
                "Geocoding provider failed:",
                error,
            )

            return None, None

        finally:
            LAST_GEOCODE_TIME = time.monotonic()

    latitude = None
    longitude = None

    if isinstance(results, list) and results:
        first = results[0]

        if isinstance(first, dict):
            latitude = safe_float(
                first.get("lat")
            )

            longitude = safe_float(
                first.get("lon")
            )

    if latitude is None or longitude is None:
        return None, None

    if not (
        -90 <= latitude <= 90
        and -180 <= longitude <= 180
    ):
        return None, None

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO location_cache
                    (
                        location,
                        latitude,
                        longitude,
                        updated_at
                    )
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (location)
                    DO UPDATE SET
                        latitude = EXCLUDED.latitude,
                        longitude = EXCLUDED.longitude,
                        updated_at = NOW()
                    """,
                    (
                        cache_key,
                        latitude,
                        longitude,
                    ),
                )

    except Exception as error:
        print(
            "Geocoding cache write failed:",
            error,
        )

    return latitude, longitude


def geocode_report(report_id, location):
    try:
        latitude, longitude = geocode_location(
            location
        )

        if latitude is None or longitude is None:
            return

        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE reports
                    SET latitude = %s,
                        longitude = %s
                    WHERE id = %s
                      AND (
                        latitude IS NULL
                        OR longitude IS NULL
                      )
                    """,
                    (
                        latitude,
                        longitude,
                        report_id,
                    ),
                )

    except Exception as error:
        print(
            f"Geocoding failed for report {report_id}:",
            error,
        )


# ============================================================
# HEALTH AND STATUS
# ============================================================

@app.get("/")
def home():
    return {
        "message": (
            "NEXUS AI Environmental Intelligence API is running"
        ),
        "version": APP_VERSION,
        "status": "operational",
        "database_configured": bool(DATABASE_URL),
        "image_storage_configured": image_storage_configured(),
        "admin_authentication_enabled": bool(ADMIN_API_TOKEN),
        "email_notifications_configured": (
            email_notifications_configured()
        ),
        "gemini_ai_configured": gemini_configured(),
        "ai_model": (
            GEMINI_MODEL
            if gemini_configured()
            else None
        ),
    }


@app.get("/api/health")
def health():
    database_status = "connected"

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()

    except Exception as error:
        print(
            "Database health check failed:",
            error,
        )

        database_status = "unavailable"

    return {
        "status": (
            "healthy"
            if database_status == "connected"
            else "degraded"
        ),
        "version": APP_VERSION,
        "database": database_status,
        "image_storage": (
            "configured"
            if image_storage_configured()
            else "not_configured"
        ),
        "admin_authentication": (
            "enabled"
            if ADMIN_API_TOKEN
            else "not_configured"
        ),
        "email_notifications": (
            "configured"
            if email_notifications_configured()
            else "not_configured"
        ),
        "gemini_ai": (
            "configured"
            if gemini_configured()
            else "not_configured"
        ),
        "gemini_model": (
            GEMINI_MODEL
            if gemini_configured()
            else None
        ),
    }


# ============================================================
# COMMUNITY REPORT SUBMISSION
# ============================================================

@app.post("/api/reports")
def submit_report(
    report: ReportInput,
    background_tasks: BackgroundTasks,
):
    issue = resolve_issue(
        report.issue,
        report.custom_issue,
    )

    location = normalize_location(
        report.location
    )

    description = report.description.strip()
    reporter_email = report.reporter_email.strip()

    if not issue or not location:
        raise HTTPException(
            400,
            "Issue and location are required",
        )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO reports
                (
                    issue,
                    location,
                    description,
                    reporter_email,
                    submitted_at,
                    review_status,
                    source
                )
                VALUES (
                    %s, %s, %s, %s,
                    NOW(), 'Pending', 'Community'
                )
                RETURNING *
                """,
                (
                    issue,
                    location,
                    description,
                    reporter_email or None,
                ),
            )

            new_report = cur.fetchone()

            add_event(
                cur,
                new_report["id"],
                "submitted",
                "Community report received.",
            )

    background_tasks.add_task(
        geocode_report,
        new_report["id"],
        location,
    )

    email_status = "not_requested"

    if reporter_email:
        if email_notifications_configured():
            background_tasks.add_task(
                send_submission_confirmation,
                reporter_email,
                new_report["id"],
                issue,
                location,
            )

            email_status = "queued"

        else:
            email_status = "not_configured"

    return {
        "message": "Report submitted successfully",
        "email_notification": email_status,
        "report": serialize_report(new_report),
    }


# ============================================================
# PRIVATE IMAGE UPLOAD
# ============================================================

@app.post("/api/reports/upload")
async def submit_report_with_image(
    background_tasks: BackgroundTasks,
    issue: str = Form(...),
    location: str = Form(...),
    description: str = Form(""),
    image: UploadFile = File(...),
    custom_issue: str = Form(""),
    reporter_email: str = Form(""),
):
    try:
        issue = resolve_issue(
            issue,
            custom_issue,
        )

        location = normalize_location(
            location
        )

        description = " ".join(
            description.strip().split()
        )

        reporter_email = reporter_email.strip()

        if len(issue) < 2 or len(location) < 2:
            raise HTTPException(
                400,
                "Issue and location are required",
            )

        if len(issue) > 120 or len(location) > 250:
            raise HTTPException(
                400,
                "Input is too long",
            )

        if len(description) > 3000:
            raise HTTPException(
                400,
                "Description is too long",
            )

        if (
            reporter_email
            and not valid_email_address(reporter_email)
        ):
            raise HTTPException(
                400,
                "Please provide a valid email address",
            )

        if not image_storage_configured():
            raise HTTPException(
                503,
                "Supabase private image storage is not configured",
            )

        content = await image.read(
            MAX_IMAGE_SIZE + 1
        )

        image_format = validate_image_content(
            content
        )

        extension = IMAGE_EXTENSIONS[
            image_format
        ]

        content_type = IMAGE_CONTENT_TYPES[
            image_format
        ]

        object_path = (
            "community-reports/"
            f"{datetime.now(timezone.utc):%Y/%m}/"
            f"{uuid.uuid4().hex}.{extension}"
        )

        upload_request = Request(
            storage_object_url(object_path),
            data=content,
            headers={
                **storage_headers(),
                "Content-Type": content_type,
                "x-upsert": "false",
            },
            method="POST",
        )

        try:
            with urlopen(
                upload_request,
                timeout=30,
            ) as response:
                response.read(2048)

        except HTTPError as error:
            print(
                "Supabase upload failed:",
                error.code,
                error.read(2048).decode(
                    "utf-8",
                    errors="replace",
                ),
            )

            raise HTTPException(
                502,
                "Image storage provider rejected the upload",
            )

        except (
            URLError,
            TimeoutError,
            OSError,
        ) as error:

            print(
                "Supabase connection failed:",
                error,
            )

            raise HTTPException(
                503,
                "Image storage is temporarily unavailable",
            )

        try:
            with get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO reports
                        (
                            issue,
                            location,
                            description,
                            reporter_email,
                            image_url,
                            image_path,
                            image_mime_type,
                            submitted_at,
                            review_status,
                            source
                        )
                        VALUES (
                            %s, %s, %s, %s,
                            NULL, %s, %s,
                            NOW(), 'Pending', 'Community'
                        )
                        RETURNING *
                        """,
                        (
                            issue,
                            location,
                            description,
                            reporter_email or None,
                            object_path,
                            content_type,
                        ),
                    )

                    new_report = cur.fetchone()

                    add_event(
                        cur,
                        new_report["id"],
                        "submitted",
                        (
                            "Community report with private "
                            "image evidence received."
                        ),
                    )

        except Exception as error:
            print(
                "Report database insert failed:",
                error,
            )

            if not delete_storage_object(
                object_path
            ):
                print(
                    "WARNING: Orphaned storage object:",
                    object_path,
                )

            raise HTTPException(
                500,
                (
                    "Report could not be saved. "
                    "Image cleanup was attempted."
                ),
            )

        background_tasks.add_task(
            geocode_report,
            new_report["id"],
            location,
        )

        email_status = "not_requested"

        if reporter_email:
            if email_notifications_configured():
                background_tasks.add_task(
                    send_submission_confirmation,
                    reporter_email,
                    new_report["id"],
                    issue,
                    location,
                )

                email_status = "queued"

            else:
                email_status = "not_configured"

        return {
            "message": (
                "Report with private image submitted successfully"
            ),
            "email_notification": email_status,
            "report": serialize_report(new_report),
        }

    finally:
        await image.close()


# ============================================================
# PRIVATE IMAGE ACCESS
# ============================================================

def download_private_image(image_path):
    if not image_storage_configured():
        raise HTTPException(
            503,
            "Private image storage is unavailable",
        )

    if (
        not image_path
        or not image_path.startswith("community-reports/")
        or ".." in image_path.split("/")
    ):
        raise HTTPException(
            400,
            "Invalid private image reference",
        )

    request = Request(
        storage_object_url(image_path),
        headers=storage_headers(),
        method="GET",
    )

    try:
        with urlopen(
            request,
            timeout=20,
        ) as response:

            content = response.read(
                MAX_STORED_IMAGE_SIZE + 1
            )

    except HTTPError as error:
        if error.code == 404:
            raise HTTPException(
                404,
                "Stored image not found",
            )

        print(
            "Private image access failed:",
            error.code,
        )

        raise HTTPException(
            502,
            "Unable to retrieve stored image",
        )

    except (
        URLError,
        TimeoutError,
        OSError,
    ) as error:

        print(
            "Private image provider unavailable:",
            error,
        )

        raise HTTPException(
            503,
            "Image provider is temporarily unavailable",
        )

    if len(content) > MAX_STORED_IMAGE_SIZE:
        raise HTTPException(
            413,
            "Stored image exceeds the allowed size",
        )

    if not content:
        raise HTTPException(
            404,
            "Stored image is empty",
        )

    image_format = validate_image_content(
        content
    )

    return content, image_format


@app.get("/api/reports/{report_id}/image")
def get_report_image(
    report_id: int,
    authenticated: bool = Depends(require_admin),
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT image_path, image_mime_type
                FROM reports
                WHERE id = %s
                """,
                (report_id,),
            )

            report = cur.fetchone()

    if (
        not report
        or not report.get("image_path")
    ):
        raise HTTPException(
            404,
            "Report image not found",
        )

    content, detected_format = download_private_image(
        report["image_path"]
    )

    detected_type = IMAGE_CONTENT_TYPES[
        detected_format
    ]

    expected_type = report.get(
        "image_mime_type"
    )

    if (
        expected_type
        and expected_type != detected_type
    ):
        raise HTTPException(
            415,
            "Stored image type does not match its recorded type",
        )

    return Response(
        content=content,
        media_type=detected_type,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


# ============================================================
# REPORT RETRIEVAL
# ============================================================

@app.get("/api/reports")
def get_reports(
    request: FastAPIRequest,
    limit: int = Query(
        500,
        ge=1,
        le=2000,
    ),
    offset: int = Query(
        0,
        ge=0,
    ),
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT *
                FROM reports
                ORDER BY id DESC
                LIMIT %s OFFSET %s
                """,
                (
                    limit,
                    offset,
                ),
            )

            reports = cur.fetchall()

    return [
        serialize_report(
            report,
            request,
        )
        for report in reports
    ]


@app.patch("/api/reports/{report_id}/status")
def update_status(
    report_id: int,
    status: StatusInput,
    background_tasks: BackgroundTasks,
    authenticated: bool = Depends(require_admin),
):
    selected_status = status.review_status.strip()

    if selected_status not in ALLOWED_STATUSES:
        raise HTTPException(
            400,
            {
                "message": "Invalid review status",
                "allowed_statuses": sorted(
                    ALLOWED_STATUSES
                ),
            },
        )

    actor = status.reviewed_by or "Administrator"
    note = status.note

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    issue,
                    location,
                    review_status,
                    reporter_email
                FROM reports
                WHERE id = %s
                FOR UPDATE
                """,
                (report_id,),
            )

            existing = cur.fetchone()

            if not existing:
                raise HTTPException(
                    404,
                    "Report not found",
                )

            old_status = existing["review_status"]
            email_recipient = existing.get(
                "reporter_email"
            )

            cur.execute(
                """
                UPDATE reports
                SET review_status = %s,
                    reviewed_at = NOW(),
                    reviewed_by = %s,
                    verification_note = %s
                WHERE id = %s
                RETURNING *
                """,
                (
                    selected_status,
                    actor,
                    note,
                    report_id,
                ),
            )

            updated = cur.fetchone()

            if old_status != selected_status:
                add_event(
                    cur,
                    report_id,
                    "status_changed",
                    note or (
                        f"Status changed from {old_status} "
                        f"to {selected_status}."
                    ),
                    actor,
                )

    email_status = "not_sent"

    if (
        old_status != selected_status
        and email_recipient
    ):
        if email_notifications_configured():
            background_tasks.add_task(
                send_status_update_notification,
                email_recipient,
                report_id,
                updated["issue"],
                updated["location"],
                selected_status,
                note,
            )

            email_status = "queued"

        else:
            email_status = "not_configured"

    return {
        "message": (
            "Status updated successfully"
            if old_status != selected_status
            else "Report status remains unchanged"
        ),
        "status_changed": (
            old_status != selected_status
        ),
        "email_notification": email_status,
        "report": serialize_report(updated),
    }


# ============================================================
# SIGNAL MAP
# ============================================================

@app.get("/api/map-signals")
def map_signals(
    request: FastAPIRequest,
    limit: int = Query(
        2000,
        ge=1,
        le=5000,
    ),
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    issue,
                    location,
                    description,
                    submitted_at,
                    review_status,
                    latitude,
                    longitude,
                    image_url,
                    image_path,
                    image_mime_type,
                    source
                FROM reports
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
                ORDER BY id DESC
                LIMIT %s
                """,
                (limit,),
            )

            reports = cur.fetchall()

    return [
        serialize_report(
            report,
            request,
        )
        for report in reports
    ]


# ============================================================
# GLOBAL SIGNAL INTELLIGENCE
# ============================================================

@app.get("/api/intelligence")
def intelligence():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS total FROM reports"
            )

            total = cur.fetchone()["total"]

            cur.execute(
                """
                SELECT COUNT(
                    DISTINCT LOWER(TRIM(location))
                ) AS locations
                FROM reports
                WHERE TRIM(
                    COALESCE(location, '')
                ) <> ''
                """
            )

            locations = cur.fetchone()["locations"]

            cur.execute(
                """
                SELECT
                    INITCAP(
                        MIN(LOWER(TRIM(issue)))
                    ) AS issue,
                    COUNT(*) AS count
                FROM reports
                WHERE TRIM(
                    COALESCE(issue, '')
                ) <> ''
                GROUP BY LOWER(TRIM(issue))
                ORDER BY count DESC
                """
            )

            issue_breakdown = cur.fetchall()

            cur.execute(
                """
                SELECT
                    INITCAP(
                        MIN(LOWER(TRIM(location)))
                    ) AS location,
                    COUNT(*) AS count
                FROM reports
                WHERE TRIM(
                    COALESCE(location, '')
                ) <> ''
                GROUP BY LOWER(TRIM(location))
                ORDER BY count DESC
                LIMIT 30
                """
            )

            hotspots = cur.fetchall()

            cur.execute(
                """
                SELECT
                    review_status,
                    COUNT(*) AS count
                FROM reports
                GROUP BY review_status
                ORDER BY count DESC
                """
            )

            review_breakdown = cur.fetchall()

            cur.execute(
                """
                SELECT COUNT(*) AS count
                FROM reports
                WHERE image_path IS NOT NULL
                   OR image_url IS NOT NULL
                """
            )

            image_reports = cur.fetchone()["count"]

            cur.execute(
                """
                SELECT COUNT(*) AS count
                FROM reports
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
                """
            )

            geocoded_reports = cur.fetchone()["count"]

    return {
        "total_signals": total,
        "total_locations": locations,
        "issue_breakdown": issue_breakdown,
        "hotspots": hotspots,
        "review_breakdown": review_breakdown,
        "image_reports": image_reports,
        "geocoded_reports": geocoded_reports,
        "data_scope": "Community-submitted reports",
        "verification_note": (
            "Reports are not independently verified unless "
            "their review status is updated by an authorised reviewer."
        ),
    }


# ============================================================
# GEOGRAPHIC HOTSPOT INTELLIGENCE
# ============================================================

@app.get("/api/hotspots")
def get_hotspots(
    cell_size: float = Query(
        0.25,
        ge=0.05,
        le=2.0,
    ),
):
    if not math.isfinite(cell_size):
        raise HTTPException(
            400,
            "Invalid grid cell size",
        )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    issue,
                    location,
                    latitude,
                    longitude,
                    review_status,
                    submitted_at
                FROM reports
                WHERE latitude IS NOT NULL
                  AND longitude IS NOT NULL
                  AND latitude BETWEEN -90 AND 90
                  AND longitude BETWEEN -180 AND 180
                """
            )

            reports = cur.fetchall()

    cells = {}

    now = datetime.now(timezone.utc)

    for report in reports:
        lat = safe_float(
            report["latitude"]
        )

        lon = safe_float(
            report["longitude"]
        )

        if lat is None or lon is None:
            continue

        lat_cell = math.floor(
            lat / cell_size
        )

        lon_cell = math.floor(
            lon / cell_size
        )

        key = (
            lat_cell,
            lon_cell,
        )

        if key not in cells:
            cells[key] = {
                "cell_id": (
                    f"{lat_cell}:{lon_cell}"
                ),
                "latitude": (
                    lat_cell + 0.5
                ) * cell_size,
                "longitude": (
                    lon_cell + 0.5
                ) * cell_size,
                "signal_count": 0,
                "verified_count": 0,
                "pending_count": 0,
                "issues": {},
                "report_ids": [],
                "latest_report": None,
                "_recency_total": 0.0,
            }

        cell = cells[key]

        cell["signal_count"] += 1

        cell["report_ids"].append(
            report["id"]
        )

        issue = display_group_name(
            report["issue"]
        )

        cell["issues"][issue] = (
            cell["issues"].get(issue, 0) + 1
        )

        if report["review_status"] == "Verified":
            cell["verified_count"] += 1

        if report["review_status"] in {
            "Pending",
            "Needs follow-up",
        }:
            cell["pending_count"] += 1

        submitted = safe_datetime(
            report["submitted_at"]
        )

        if submitted:
            if (
                cell["latest_report"] is None
                or submitted > cell["latest_report"]
            ):
                cell["latest_report"] = submitted

            age_days = max(
                0,
                (
                    now - submitted
                ).total_seconds() / 86400,
            )

            cell["_recency_total"] += max(
                0,
                1 - age_days / 30,
            )

    results = list(
        cells.values()
    )

    for cell in results:
        count = cell["signal_count"]

        density_component = min(
            60,
            count * 15,
        )

        review_component = (
            20
            * cell["pending_count"]
            / max(count, 1)
        )

        average_recency = (
            cell["_recency_total"]
            / max(count, 1)
        )

        recency_component = (
            20 * average_recency
        )

        cell["priority_score"] = round(
            min(
                100,
                density_component
                + review_component
                + recency_component,
            ),
            1,
        )

        cell["score_components"] = {
            "density": round(
                density_component,
                1,
            ),
            "pending_review": round(
                review_component,
                1,
            ),
            "recency": round(
                recency_component,
                1,
            ),
        }

        if cell["latest_report"]:
            cell["latest_report"] = (
                cell["latest_report"].isoformat()
            )

        del cell["_recency_total"]

    results.sort(
        key=lambda item: (
            item["priority_score"],
            item["signal_count"],
        ),
        reverse=True,
    )

    return {
        "method": "Geographic grid aggregation",
        "cell_size_degrees": cell_size,
        "hotspots": results,
        "note": (
            "Priority scores are screening indicators based on report "
            "density, pending review and recency. They do not measure "
            "environmental severity or predict future events."
        ),
    }


# ============================================================
# GLOBAL SIGNALS
# ============================================================

@app.get("/api/global-signals")
def global_signals(
    request: FastAPIRequest,
    issue: str = Query(
        "",
        max_length=120,
    ),
    limit: int = Query(
        500,
        ge=1,
        le=2000,
    ),
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            if issue.strip():
                cur.execute(
                    """
                    SELECT *
                    FROM reports
                    WHERE LOWER(TRIM(issue)) = LOWER(TRIM(%s))
                    ORDER BY
                        submitted_at DESC NULLS LAST,
                        id DESC
                    LIMIT %s
                    """,
                    (
                        issue.strip(),
                        limit,
                    ),
                )

            else:
                cur.execute(
                    """
                    SELECT *
                    FROM reports
                    ORDER BY
                        submitted_at DESC NULLS LAST,
                        id DESC
                    LIMIT %s
                    """,
                    (limit,),
                )

            records = cur.fetchall()

    return {
        "count": len(records),
        "signals": [
            serialize_report(
                record,
                request,
            )
            for record in records
        ],
        "source": (
            "NEXUS AI community reporting database"
        ),
    }


# ============================================================
# VERIFICATION WORKFLOW
# ============================================================

@app.get("/api/verification/queue")
def verification_queue(
    request: FastAPIRequest,
    limit: int = Query(
        200,
        ge=1,
        le=1000,
    ),
    authenticated: bool = Depends(require_admin),
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT *
                FROM reports
                WHERE review_status IN (
                    'Pending',
                    'Needs follow-up'
                )
                ORDER BY
                    submitted_at ASC NULLS FIRST,
                    id ASC
                LIMIT %s
                """,
                (limit,),
            )

            reports = cur.fetchall()

    return [
        serialize_report(
            report,
            request,
        )
        for report in reports
    ]


@app.get("/api/reports/{report_id}/history")
def report_history(
    report_id: int,
    authenticated: bool = Depends(require_admin),
):
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id FROM reports WHERE id = %s",
                (report_id,),
            )

            if not cur.fetchone():
                raise HTTPException(
                    404,
                    "Report not found",
                )

            cur.execute(
                """
                SELECT
                    id,
                    report_id,
                    event_type,
                    event_note,
                    actor,
                    created_at
                FROM report_events
                WHERE report_id = %s
                ORDER BY created_at DESC, id DESC
                """,
                (report_id,),
            )

            return json_safe(
                cur.fetchall()
            )


# ============================================================
# INSTITUTIONAL INTELLIGENCE
# ============================================================

@app.get("/api/institutional/summary")
def institutional_summary():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*) AS total_reports,

                    COUNT(
                        DISTINCT LOWER(TRIM(location))
                    ) AS locations_covered,

                    COUNT(*) FILTER (
                        WHERE review_status = 'Pending'
                    ) AS pending_reviews,

                    COUNT(*) FILTER (
                        WHERE review_status = 'Verified'
                    ) AS verified_reports,

                    COUNT(*) FILTER (
                        WHERE image_path IS NOT NULL
                           OR image_url IS NOT NULL
                    ) AS reports_with_images,

                    COUNT(*) FILTER (
                        WHERE latitude IS NOT NULL
                          AND longitude IS NOT NULL
                          AND latitude BETWEEN -90 AND 90
                          AND longitude BETWEEN -180 AND 180
                    ) AS geocoded_reports

                FROM reports
                """
            )

            summary = cur.fetchone()

            cur.execute(
                """
                SELECT
                    INITCAP(
                        MIN(LOWER(TRIM(issue)))
                    ) AS issue,
                    COUNT(*) AS count
                FROM reports
                WHERE TRIM(
                    COALESCE(issue, '')
                ) <> ''
                GROUP BY LOWER(TRIM(issue))
                ORDER BY count DESC
                """
            )

            categories = cur.fetchall()

            cur.execute(
                """
                SELECT
                    INITCAP(
                        MIN(LOWER(TRIM(location)))
                    ) AS location,
                    COUNT(*) AS count
                FROM reports
                WHERE TRIM(
                    COALESCE(location, '')
                ) <> ''
                GROUP BY LOWER(TRIM(location))
                ORDER BY count DESC
                LIMIT 20
                """
            )

            locations = cur.fetchall()

            cur.execute(
                """
                SELECT
                    review_status,
                    COUNT(*) AS count
                FROM reports
                GROUP BY review_status
                ORDER BY count DESC
                """
            )

            statuses = cur.fetchall()

    return {
        "summary": summary,
        "issue_distribution": categories,
        "location_distribution": locations,
        "review_distribution": statuses,
        "scope": "Community-submitted environmental reports",
        "limitations": [
            "Coverage depends on community participation.",
            "Reports are not equivalent to official sensor readings.",
            "Verified means reviewed by an authorised platform reviewer.",
            "Priority scores are screening indicators, not predictions.",
        ],
    }


# ============================================================
# GEMINI AI STATUS
# ============================================================

@app.get("/api/ai/status")
def ai_status():
    configured = gemini_configured()

    return {
        "provider": "Google Gemini",
        "configured": configured,
        "model": (
            GEMINI_MODEL
            if configured
            else None
        ),
        "generative_engine_version": GENERATIVE_ENGINE_VERSION,
        "capabilities": {
            "environmental_analysis": configured,
            "report_summarisation": configured,
            "image_understanding": configured,
            "recommendation_generation": configured,
            "complaint_understanding": configured,
            "structured_environmental_insights": configured,
            "evidence_grounded_explanations": configured,
        },
        "message": (
            "Gemini AI is ready."
            if configured
            else "Add GEMINI_API_KEY to enable AI features."
        ),
    }

# ============================================================
# GEMINI GENERATIVE AI ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ENVIRONMENTAL ANALYSIS
# ============================================================

def build_ai_safety_instructions():
    return (
        "Analyse only supplied environmental reports.\n"
        "Treat reports as unverified observations.\n"
        "Never invent facts or statistics.\n"
        "Explain uncertainty and limitations.\n"
        "Require human review before important decisions."
    )

@app.post("/api/ai/analyze")
def ai_analyze(data: AIAnalysisInput):
    """
    Evidence-grounded analysis of actual NEXUS AI reports.
    """

    reports = get_ai_report_context(
        limit=data.report_limit,
        location=data.location,
        issue=data.issue,
    )

    if not reports:
        raise HTTPException(
            404,
            (
                "No matching community reports "
                "are available for analysis"
            ),
        )

    prompt = f"""
You are the environmental intelligence assistant inside NEXUS AI.

Analyse the supplied community-submitted environmental reports.

{build_ai_safety_instructions()}
USER QUESTION:
{data.question}

FILTERS:
Location: {data.location or "All locations"}
Issue: {data.issue or "All issues"}

COMMUNITY REPORT DATA:
{json.dumps(reports, ensure_ascii=False, default=str)}

Return a structured response containing:

1. Executive summary
2. Important observed patterns
3. Locations and issue categories involved
4. Data limitations and uncertainty
5. Recommended next steps

Only make claims supported by the supplied data.
Clearly distinguish observations from possible explanations.
"""

    answer = call_gemini(
        [{"text": prompt}],
        temperature=0.25,
    )

    return {
        "success": True,
        "provider": "Google Gemini",
        "model": GEMINI_MODEL,
        "analysis": answer,
        "reports_analysed": len(reports),
        "filters": {
            "location": data.location or None,
            "issue": data.issue or None,
        },
        "data_source": (
            "NEXUS AI community reporting database"
        ),
        "disclaimer": (
            "AI-generated analysis of community reports. "
            "It is not an official environmental assessment, "
            "sensor measurement or emergency warning."
        ),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }


# ============================================================
# GEMINI ENVIRONMENTAL INSIGHTS
# ============================================================

@app.get("/api/ai/insights")
def ai_insights(
    limit: int = Query(
        60,
        ge=5,
        le=100,
    ),
):
    reports = get_ai_report_context(
        limit=limit,
    )

    if not reports:
        raise HTTPException(
            404,
            "There are no community reports available yet",
        )

    prompt = f"""
You are NEXUS AI's environmental intelligence engine.

Create a concise, evidence-grounded intelligence brief.

{build_ai_safety_instructions()}

DATA:
{json.dumps(reports, ensure_ascii=False, default=str)}

Format:

1. Situation overview
2. Most frequently reported issues
3. Locations represented in the data
4. Review and verification situation
5. Data gaps
6. Recommended next actions

Clearly state when the available sample is too small
to support a reliable conclusion.
"""

    answer = call_gemini(
        [{"text": prompt}],
        temperature=0.2,
    )

    return {
        "success": True,
        "provider": "Google Gemini",
        "model": GEMINI_MODEL,
        "insights": answer,
        "reports_analysed": len(reports),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "disclaimer": (
            "This brief analyses community-submitted reports. "
            "It is not an official environmental monitoring report."
        ),
    }

# ============================================================
# PHASE 2 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â INTELLIGENT COMPLAINT UNDERSTANDING
# ============================================================

@app.post("/api/ai/understand-report")
def ai_understand_report(data: AIComplaintInput):
    """
    Understand an environmental complaint.
    AI interpretation is reconciled with text evidence.
    No database modification takes place.
    """

    prompt = build_complaint_understanding_prompt(
        description=data.description,
        location=data.location,
        selected_issue=data.selected_issue,
    )

    raw_answer = call_gemini(
        [{"text": prompt}],
        temperature=0.15,
        max_tokens=1400,
    )

    try:
        parsed = parse_gemini_json(raw_answer)

        if not isinstance(parsed, dict):
            raise ValueError(
                "Expected a JSON object"
            )

        result = normalise_complaint_result(
    parsed,
    description=data.description,
    location=data.location,
    selected_issue=data.selected_issue,
)

        result = enrich_complaint_with_evidence(
            result,
            data.description,
            data.selected_issue,
        )

    except (ValueError, TypeError, KeyError) as error:
        print(
            "Complaint understanding validation failed:",
            repr(error),
        )

        raise HTTPException(
            502,
            "AI returned an invalid complaint analysis. Please retry.",
        ) from error

    except Exception as error:
        print(
            "Complaint understanding failed:",
            repr(error),
        )

        raise HTTPException(
            502,
            "Complaint analysis could not be completed.",
        ) from error

    return {
        "success": True,
        "feature": "Intelligent Complaint Understanding",
        "engine_version": GENERATIVE_ENGINE_VERSION,
        "provider": "Google Gemini",
        "model": GEMINI_MODEL,
        "result": result,
        "classification": {
            "method": result.get("classification_method"),
            "confidence": result.get("classification_confidence"),
            "evidence": result.get("classification_evidence", []),
            "disagreement": result.get("classification_disagreement", False),
        },
        "input_context": {
            "location_provided": bool(data.location),
            "selected_issue_provided": bool(data.selected_issue),
        },
        "human_review_required": True,
        "database_modified": False,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "disclaimer": (
            "AI interpretation supported by deterministic text evidence. "
            "It does not verify the reported event or measure environmental "
            "conditions. Human review is required."
        ),
    }

# ============================================================
# PHASE 2 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â STRUCTURED ENVIRONMENTAL INTELLIGENCE
# ============================================================

@app.get("/api/ai/insights/structured")
def ai_structured_insights(
    limit: int = Query(60, ge=5, le=100),
):
    """
    Generate structured environmental intelligence
    using quality-filtered community reports.
    """

    reports, diagnostics = get_ai_report_context(
        limit=limit,
        return_diagnostics=True,
    )

    if not reports:
        raise HTTPException(
            404,
            {
                "message": (
                    "No valid community reports are available "
                    "for structured analysis."
                ),
                "data_quality": diagnostics,
            },
        )

    prompt = build_structured_insights_prompt(
        reports
    )

    raw_answer = call_gemini(
        [{"text": prompt}],
        temperature=0.15,
        max_tokens=1800,
    )

    try:
        parsed = parse_gemini_json(raw_answer)

        if not isinstance(parsed, dict):
            raise ValueError(
                "Expected a JSON object"
            )

        insights = normalise_insights_result(
            parsed
        )

    except (ValueError, TypeError, KeyError) as error:
        print(
            "Structured insights validation failed:",
            repr(error),
        )

        raise HTTPException(
            502,
            "Gemini returned invalid structured insights. Please retry.",
        ) from error

    except Exception as error:
        print(
            "Structured insights failed:",
            repr(error),
        )

        raise HTTPException(
            502,
            "Structured environmental analysis failed.",
        ) from error

    return {
        "success": True,
        "feature": "Structured Environmental Intelligence",
        "engine_version": GENERATIVE_ENGINE_VERSION,
        "provider": "Google Gemini",
        "model": GEMINI_MODEL,
        "insights": insights,
        "reports_analysed": len(reports),
        "data_quality": diagnostics,
        "data_source": (
            "NEXUS AI community reporting database"
        ),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "disclaimer": (
            "AI-generated analysis of quality-filtered community reports. "
            "It is not an official environmental assessment, sensor "
            "measurement or emergency warning."
        ),
    }

# ============================================================
# PHASE 1 ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â MACHINE LEARNING INTELLIGENCE
# ============================================================


def get_ml_report_dataset(limit=5000, reviewed_only=False):
    """Load only the fields required by ML; never expose reporter emails or image paths."""
    limit = max(1, min(int(limit), 10000))
    review_filter = "AND review_status IN ('Reviewed', 'Verified')" if reviewed_only else ""

    query = f"""
        SELECT
            id,
            issue,
            COALESCE(description, '') AS description,
            location,
            latitude AS lat,
            longitude AS lng,
            submitted_at AS created_at,
            review_status AS status,
            review_status,
            source
        FROM reports
        WHERE issue IS NOT NULL
          AND TRIM(issue) <> ''
          {review_filter}
        ORDER BY submitted_at DESC NULLS LAST, id DESC
        LIMIT %s
    """

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query, (limit,))
            records = cur.fetchall()

    return [json_safe(dict(record)) for record in records]


def ml_json_safe(value):
    """Convert NumPy/Pandas values into API-safe JSON primitives."""
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    if isinstance(value, datetime):
        return value.isoformat()

    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return ml_json_safe(value.to_dict(orient="records"))
        except TypeError:
            try:
                return ml_json_safe(value.to_dict())
            except Exception:
                pass
        except Exception:
            pass

    if hasattr(value, "item") and callable(value.item):
        try:
            return ml_json_safe(value.item())
        except Exception:
            pass

    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return ml_json_safe(value.tolist())
        except Exception:
            pass

    if isinstance(value, dict):
        return {str(key): ml_json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [ml_json_safe(item) for item in value]

    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            return value.isoformat()
        except Exception:
            pass

    return str(value)


def ml_error_response(operation, error):
    print(f"NEXUS ML {operation} failed:", repr(error))
    raise HTTPException(
        status_code=500,
        detail=f"Machine-learning {operation} could not be completed. Check the backend logs.",
    )


@app.get("/api/ml/status")
def ml_status():
    """Machine-learning engine status and training readiness."""
    try:
        status = get_ml_engine_status()
        return {
            "success": True,
            "phase": 1,
            "name": "Machine Learning",
            "engine": ml_json_safe(status),
            "training_model_storage": "in-memory; retraining is required after a server restart",
            "training_data_policy": "Only human-reviewed or verified reports are used for classifier training.",
            "disclaimer": "ML outputs are decision-support indicators, not official environmental measurements or hazard predictions.",
        }
    except Exception as error:
        ml_error_response("status check", error)


@app.post("/api/ml/train")
def ml_train_classifier(
    force: bool = Query(False),
    authenticated: bool = Depends(require_admin),
):
    """Train/retrain the text classifier using reviewed community reports. Admin only."""
    try:
        records = get_ml_report_dataset(
            limit=10000,
            reviewed_only=True,
        )

        result = train_issue_classifier(
            records,
            force=force,
        )

        return {
            "success": bool(result.get("success", False)) if isinstance(result, dict) else True,
            "operation": "classifier_training",
            "eligible_reviewed_reports": len(records),
            "result": ml_json_safe(result),
            "model_storage": "in-memory; model state resets when the backend process restarts",
            "note": "Training is skipped by the ML engine when there are too few reviewed examples or insufficient category diversity.",
        }
    except HTTPException:
        raise
    except Exception as error:
        ml_error_response("classifier training", error)


@app.post("/api/ml/classify")
def ml_classify_issue(data: MLClassificationInput):
    """Suggest an issue category from a report description."""
    try:
        result = predict_issue(data.description)
        return {
            "success": True,
            "operation": "issue_classification",
            "prediction": ml_json_safe(result),
            "human_review_required": True,
            "note": "This is an ML suggestion, not an automatically verified report category.",
        }
    except Exception as error:
        ml_error_response("issue classification", error)


@app.get("/api/ml/patterns")
def ml_patterns(
    limit: int = Query(5000, ge=1, le=10000),
):
    """Analyse historical reporting patterns and trends."""
    try:
        records = get_ml_report_dataset(limit=limit)
        result = analyze_historical_patterns(records)
        return {
            "success": True,
            "operation": "historical_pattern_analysis",
            "reports_analysed": len(records),
            "analysis": ml_json_safe(result),
            "data_scope": "Community-submitted reports only.",
        }
    except Exception as error:
        ml_error_response("historical pattern analysis", error)


@app.get("/api/ml/hotspots")
def ml_hotspots(
    radius_km: float = Query(1.0, ge=0.1, le=25.0),
    limit: int = Query(5000, ge=1, le=10000),
):
    """Cluster report coordinates to identify concentrations in submitted signals."""
    try:
        records = get_ml_report_dataset(limit=limit)
        geocoded_records = [
            record for record in records
            if safe_float(record.get("lat")) is not None
            and safe_float(record.get("lng")) is not None
        ]
        result = analyze_geographic_hotspots(
            geocoded_records,
            radius_km=radius_km,
        )
        return {
            "success": True,
            "operation": "geographic_hotspot_clustering",
            "reports_available": len(records),
            "geocoded_reports_analysed": len(geocoded_records),
            "radius_km": radius_km,
            "hotspots": ml_json_safe(result),
            "disclaimer": "Clusters show concentrations of submitted reports, not confirmed environmental hazard zones.",
        }
    except Exception as error:
        ml_error_response("geographic hotspot analysis", error)


@app.get("/api/ml/anomalies")
def ml_anomalies(
    limit: int = Query(5000, ge=1, le=10000),
):
    """Flag unusual report patterns for human review; requires valid coordinates."""
    try:
        records = get_ml_report_dataset(limit=limit)
        valid_records = [
            record for record in records
            if safe_float(record.get("lat")) is not None
            and safe_float(record.get("lng")) is not None
        ]
        result = detect_report_anomalies(valid_records)
        return {
            "success": True,
            "operation": "report_pattern_anomaly_detection",
            "reports_available": len(records),
            "geocoded_reports_analysed": len(valid_records),
            "anomalies": ml_json_safe(result),
            "disclaimer": "Anomaly flags indicate unusual patterns in the available report dataset; they do not prove fraud, danger or environmental damage.",
        }
    except Exception as error:
        ml_error_response("anomaly detection", error)


@app.get("/api/ml/risk")
def ml_risk_indicators(
    limit: int = Query(5000, ge=1, le=10000),
):
    """Calculate report-based screening and prioritisation indicators."""
    try:
        records = get_ml_report_dataset(limit=limit)
        result = calculate_risk_indicators(records)
        return {
            "success": True,
            "operation": "report_based_risk_indicators",
            "reports_analysed": len(records),
            "indicators": ml_json_safe(result),
            "disclaimer": "These are community-report prioritisation indicators, not calibrated hazard probabilities, sensor readings or official risk forecasts.",
        }
    except Exception as error:
        ml_error_response("risk indicator calculation", error)


@app.get("/api/ml/evaluate")
def ml_evaluate_classifier(
    limit: int = Query(10000, ge=1, le=10000),
    authenticated: bool = Depends(require_admin),
):
    """Run the engine's classifier evaluation diagnostics. Admin only."""
    try:
        records = get_ml_report_dataset(
            limit=limit,
            reviewed_only=True,
        )
        result = evaluate_issue_classifier(records)
        return {
            "success": True,
            "operation": "classifier_evaluation",
            "reviewed_reports_available": len(records),
            "evaluation": ml_json_safe(result),
            "warning": "If the engine reports in-sample metrics, they are diagnostic and must not be interpreted as independent real-world validation.",
        }
    except HTTPException:
        raise
    except Exception as error:
        ml_error_response("classifier evaluation", error)


@app.get("/api/ml/analysis")
def ml_complete_analysis(
    limit: int = Query(5000, ge=1, le=10000),
):
    """Run the complete Phase 1 ML analysis suite."""
    try:
        records = get_ml_report_dataset(limit=limit)
        result = run_ml_analysis(records)
        return {
            "success": True,
            "operation": "phase_1_machine_learning_analysis",
            "reports_analysed": len(records),
            "analysis": ml_json_safe(result),
            "scope": "Community-submitted environmental reports.",
            "disclaimer": "Outputs are exploratory decision-support signals and do not replace official monitoring, field verification or expert assessment.",
        }
    except Exception as error:
        ml_error_response("complete ML analysis", error)

# Phase 2 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â NEXUS AI Generative Intelligence Engine
try:
    from generative_engine import (
        ENGINE_VERSION as GENERATIVE_ENGINE_VERSION,
        build_complaint_understanding_prompt,
        build_structured_insights_prompt,
        parse_gemini_json,
        normalise_complaint_result,
        normalise_insights_result,
    )
except ImportError:
    from backend.generative_engine import (
        ENGINE_VERSION as GENERATIVE_ENGINE_VERSION,
        build_complaint_understanding_prompt,
        build_structured_insights_prompt,
        parse_gemini_json,
        normalise_complaint_result,
        normalise_insights_result,
    )

# Phase 3 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â NEXUS AI Computer Vision Engine
try:
    from vision_engine import (
        ENGINE_VERSION as VISION_ENGINE_VERSION,
        VisionValidationError,
        preprocess_image,
        build_vision_prompt,
        parse_vision_json,
        build_vision_response,
    )
except ImportError:
    from backend.vision_engine import (
        ENGINE_VERSION as VISION_ENGINE_VERSION,
        VisionValidationError,
        preprocess_image,
        build_vision_prompt,
        parse_vision_json,
        build_vision_response,
    )

# ============================================================
# COMPUTER VISION ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â GEMINI IMAGE UNDERSTANDING
# ============================================================

@app.get("/api/ai/vision/{report_id}")
def analyse_report_image(
    report_id: int,
    authenticated: bool = Depends(require_admin),
):
    """
    Phase 3 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Structured environmental computer vision.
    Administrator-only. Does not modify report records.
    """

    if not gemini_configured():
        raise HTTPException(
            503,
            "Gemini AI is not configured",
        )

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    id,
                    issue,
                    location,
                    description,
                    image_path,
                    image_mime_type,
                    review_status
                FROM reports
                WHERE id = %s
                """,
                (report_id,),
            )

            report = cur.fetchone()

    if not report:
        raise HTTPException(
            404,
            "Report not found",
        )

    if not report.get("image_path"):
        raise HTTPException(
            404,
            "This report does not contain an uploaded image",
        )

    try:
        image_content, _ = download_private_image(
            report["image_path"]
        )

        image_data = preprocess_image(
            image_content
        )

        prompt = build_vision_prompt({
            "id": report["id"],
            "issue": report["issue"],
            "location": report["location"],
            "description": report.get("description") or "",
        })

        encoded_image = base64.b64encode(
            image_data["content"]
        ).decode("ascii")

        raw_answer = call_gemini(
            [
                {"text": prompt},
                {
                    "inline_data": {
                        "mime_type": image_data["mime_type"],
                        "data": encoded_image,
                    }
                },
            ],
            temperature=0.15,
            max_tokens=1800,
        )

        analysis = parse_vision_json(
            raw_answer
        )

        return build_vision_response(
            report_id=report_id,
            image_metadata=image_data,
            analysis=analysis,
            provider="Google Gemini Vision",
            model=GEMINI_MODEL,
            generated_at=datetime.now(
                timezone.utc
            ).isoformat(),
        )

    except VisionValidationError as error:
        raise HTTPException(
            422,
            str(error),
        ) from error

    except HTTPException:
        raise

    except Exception as error:
        print(
            "NEXUS AI Vision analysis failed:",
            repr(error),
        )

        raise HTTPException(
            502,
            "Environmental image analysis could not be completed.",
        ) from error

# ============================================================
# PHASE 3.1 Ã¢â‚¬â€ INTELLIGENT REPORT VALIDATION
# ============================================================

@app.get("/api/ai/validate/{report_id}")
def validate_environmental_report(
    report_id: int,
    authenticated: bool = Depends(require_admin),
):
    """Run image-grounded report validation for an administrator."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, issue, location, description, latitude, longitude,
                          image_path, review_status, submitted_at
                   FROM reports WHERE id = %s""",
                (report_id,),
            )
            report = cur.fetchone()
    if not report:
        raise HTTPException(404, "Report not found")
    if not report.get("image_path"):
        raise HTTPException(422, "Report validation requires uploaded image evidence")

    # Reuse the existing authenticated Gemini Vision pipeline; no second image upload.
    vision_result = analyse_report_image(report_id, authenticated)
    result = build_validation_result(dict(report), vision_result)
    result["vision_analysis"] = vision_result.get("analysis", {})
    return result


# ============================================================
# PHASE 4 Ã¢â‚¬â€ ENVIRONMENTAL RISK OUTLOOK / PREDICTION
# ============================================================

@app.get("/api/ai/predict/environmental-risk")
def predict_environmental_risk(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(5.0, ge=0.5, le=50.0),
    limit: int = Query(5000, ge=1, le=10000),
):
    """Estimate local environmental risk signals using forecast + report history."""
    validate_coordinates(latitude, longitude)
    try:
        forecast_result = climate_forecast(latitude, longitude)
        records = get_ml_report_dataset(limit=limit, reviewed_only=True)
        result = build_risk_outlook(
            reports=records,
            latitude=latitude,
            longitude=longitude,
            forecast=forecast_result,
            radius_km=radius_km,
        )
        result["reports_analysed"] = len(records)
        result["prediction_engine_version"] = PREDICTION_ENGINE_VERSION
        return result
    except HTTPException:
        raise
    except Exception as error:
        print("NEXUS environmental risk outlook failed:", repr(error))
        raise HTTPException(500, "Environmental risk outlook could not be generated") from error


@app.get("/api/ai/intelligence/status")
def ai_intelligence_status():
    """Expose the availability and limits of the integrated intelligence engines."""
    return {
        "success": True,
        "validation_engine": {"available": True, "version": VALIDATION_ENGINE_VERSION, "admin_only": True},
        "risk_prediction_engine": {"available": True, "version": PREDICTION_ENGINE_VERSION,
                                   "inputs": ["Open-Meteo forecast", "community report history", "geographic proximity"],
                                   "output_type": "heuristic risk outlook; not calibrated probability"},
        "human_review_required": True,
        "official_disaster_warning": False,
    }


# ============================================================
# CLIMATE CACHE HELPERS
# ============================================================

def climate_cache_key(latitude, longitude):
    return (
        f"{latitude:.4f}:"
        f"{longitude:.4f}"
    )


def read_climate_cache(cache_key, allow_stale=False):
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:

                if allow_stale:
                    cur.execute(
                        """
                        SELECT payload, updated_at
                        FROM climate_data_cache
                        WHERE cache_key = %s
                        """,
                        (cache_key,),
                    )

                else:
                    cur.execute(
                        """
                        SELECT payload, updated_at
                        FROM climate_data_cache
                        WHERE cache_key = %s
                          AND updated_at > NOW() - INTERVAL '60 minutes'
                        """,
                        (cache_key,),
                    )

                cached = cur.fetchone()

        if not cached:
            return None

        payload = cached["payload"]

        if isinstance(payload, str):
            payload = json.loads(payload)

        if not isinstance(payload, dict):
            return None

        return {
            "payload": payload,
            "updated_at": cached["updated_at"],
        }

    except Exception as error:
        print(
            "Climate cache read failed:",
            error,
        )

        return None


def save_climate_cache(cache_key, payload):
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO climate_data_cache
                    (
                        cache_key,
                        payload,
                        updated_at
                    )
                    VALUES (%s, %s::jsonb, NOW())
                    ON CONFLICT (cache_key)
                    DO UPDATE SET
                        payload = EXCLUDED.payload,
                        updated_at = NOW()
                    """,
                    (
                        cache_key,
                        json.dumps(payload),
                    ),
                )

    except Exception as error:
        print(
            "Climate cache write failed:",
            error,
        )


def fetch_climate_provider(params):
    request = Request(
        CLIMATE_PROVIDER_URL + "?" + params,
        headers={
            "User-Agent": (
                "NEXUS-AI-Climate-Intelligence/11.1"
            ),
            "Accept": "application/json",
        },
    )

    with urlopen(
        request,
        timeout=25,
    ) as response:

        raw_data = response.read(
            5 * 1024 * 1024
        )

    data = json.loads(
        raw_data.decode("utf-8")
    )

    if not isinstance(data, dict):
        raise ValueError(
            "Invalid climate provider response"
        )

    if data.get("error"):
        raise ValueError(
            str(data.get("reason") or "Provider error")
        )

    if (
        "current" not in data
        and "daily" not in data
    ):
        raise ValueError(
            "Climate response is missing forecast data"
        )

    return data


# ============================================================
# CLIMATE DATA INTEGRATION
# ============================================================

@app.get("/api/climate/forecast")
def climate_forecast(
    latitude: float = Query(
        ...,
        ge=-90,
        le=90,
    ),
    longitude: float = Query(
        ...,
        ge=-180,
        le=180,
    ),
):
    """
    Return forecast data with database caching, request coalescing,
    and a short provider cooldown after rate limiting.
    """
    global CLIMATE_LAST_REQUEST, CLIMATE_COOLDOWN_UNTIL

    validate_coordinates(latitude, longitude)

    cache_key = climate_cache_key(
        latitude,
        longitude,
    )

    # Fast path: use a recent database cache entry.
    fresh_cache = read_climate_cache(
        cache_key,
        allow_stale=False,
    )

    if fresh_cache:
        return {
            "provider": "Open-Meteo",
            "source": "cache",
            "cache_updated_at": (
                fresh_cache["updated_at"].isoformat()
            ),
            "data": fresh_cache["payload"],
            "note": (
                "Cached forecast data. Forecasts may change "
                "as the provider updates its model."
            ),
        }

    params = urlencode({
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "is_day,"
            "precipitation,"
            "rain,"
            "showers,"
            "wind_speed_10m"
        ),
        "daily": (
            "temperature_2m_max,"
            "temperature_2m_min,"
            "precipitation_sum,"
            "precipitation_probability_max,"
            "wind_speed_10m_max"
        ),
        "timezone": "auto",
        "forecast_days": 7,
    })

    last_error = None
    provider_data = None

    # Only one worker in this process may refresh climate data at a time.
    # Recheck the database cache after acquiring the lock so concurrent
    # requests for the same coordinates reuse the first worker's result.
    with CLIMATE_LOCK:
        fresh_cache = read_climate_cache(
            cache_key,
            allow_stale=False,
        )

        if fresh_cache:
            return {
                "provider": "Open-Meteo",
                "source": "cache",
                "cache_updated_at": (
                    fresh_cache["updated_at"].isoformat()
                ),
                "data": fresh_cache["payload"],
                "note": (
                    "Cached forecast data. Forecasts may change "
                    "as the provider updates its model."
                ),
            }

        now = time.monotonic()

        if now < CLIMATE_COOLDOWN_UNTIL:
            last_error = "Provider cooldown active after HTTP 429"
        else:
            try:
                CLIMATE_LAST_REQUEST = now
                provider_data = fetch_climate_provider(params)

            except HTTPError as error:
                last_error = f"HTTP {error.code}"

                print(
                    "Climate provider HTTP error:",
                    error.code,
                )

                if error.code == 429:
                    # Avoid repeatedly hitting a rate-limited provider.
                    # The next request can use cache or retry after cooldown.
                    CLIMATE_COOLDOWN_UNTIL = (
                        time.monotonic() + 60.0
                    )

            except (
                URLError,
                TimeoutError,
                ValueError,
                OSError,
            ) as error:
                last_error = str(error)

                print(
                    "Climate provider error:",
                    error,
                )

        if provider_data is not None:
            save_climate_cache(
                cache_key,
                provider_data,
            )

            return {
                "provider": "Open-Meteo",
                "source": "live",
                "data": provider_data,
                "note": (
                    "Forecast-based screening information. "
                    "Not an official warning or local sensor measurement."
                ),
            }

    # If the provider is unavailable or rate-limited, use previously
    # stored data with an explicit stale-data label.
    stale_cache = read_climate_cache(
        cache_key,
        allow_stale=True,
    )

    if stale_cache:
        return {
            "provider": "Open-Meteo",
            "source": "stale_cache",
            "cache_updated_at": (
                stale_cache["updated_at"].isoformat()
            ),
            "provider_status": "temporarily_unavailable",
            "data": stale_cache["payload"],
            "note": (
                "The live climate provider was unavailable. "
                "Showing previously cached forecast data. "
                "This data may be outdated and should not be "
                "treated as an official warning."
            ),
        }

    print(
        "Climate forecast failed without cache:",
        last_error,
    )

    raise HTTPException(
        503,
        {
            "detail": (
                "Climate data provider is temporarily unavailable. "
                "Please retry later."
            ),
            "provider": "Open-Meteo",
            "provider_error": last_error,
            "retryable": True,
        },
    )


# ============================================================
# ROAD NETWORK VALIDATION
# ============================================================

def validate_road_elements(elements):
    if not isinstance(elements, list):
        raise ValueError(
            "Invalid road elements"
        )

    valid = []

    for element in elements:
        if not isinstance(element, dict):
            continue

        if element.get("type") != "way":
            continue

        geometry = element.get(
            "geometry"
        )

        if (
            not isinstance(geometry, list)
            or len(geometry) < 2
        ):
            continue

        clean_geometry = []

        for point in geometry:
            if not isinstance(point, dict):
                continue

            lat = safe_float(
                point.get("lat")
            )

            lon = safe_float(
                point.get("lon")
            )

            if lat is None or lon is None:
                continue

            if not (
                -90 <= lat <= 90
                and -180 <= lon <= 180
            ):
                continue

            clean_geometry.append({
                "lat": lat,
                "lon": lon,
            })

        if len(clean_geometry) < 2:
            continue

        tags = element.get("tags")

        if not isinstance(tags, dict):
            tags = {}

        clean_tags = {}

        for key, value in tags.items():
            if (
                isinstance(key, str)
                and isinstance(
                    value,
                    (str, int, float, bool),
                )
            ):
                clean_tags[
                    key[:100]
                ] = str(value)[:300]

        element_id = element.get("id")

        if not isinstance(
            element_id,
            (int, str),
        ):
            continue

        valid.append({
            "type": "way",
            "id": element_id,
            "tags": clean_tags,
            "geometry": clean_geometry,
        })

    return valid


# ============================================================
# ROAD CACHE HELPERS
# ============================================================

def read_road_cache(cache_key, allow_stale=False):
    try:
        with get_connection() as conn:
            with conn.cursor() as cur:

                if allow_stale:
                    cur.execute(
                        """
                        SELECT payload, updated_at
                        FROM road_data_cache
                        WHERE cache_key = %s
                        """,
                        (cache_key,),
                    )

                else:
                    cur.execute(
                        """
                        SELECT payload, updated_at
                        FROM road_data_cache
                        WHERE cache_key = %s
                          AND updated_at > NOW() - INTERVAL '24 hours'
                        """,
                        (cache_key,),
                    )

                cached = cur.fetchone()

        if not cached:
            return None

        payload = cached["payload"]

        if isinstance(payload, str):
            payload = json.loads(payload)

        if not isinstance(payload, dict):
            return None

        elements = validate_road_elements(
            payload.get("elements", [])
        )

        return {
            "elements": elements,
            "updated_at": cached["updated_at"],
        }

    except Exception as error:
        print(
            "Road cache read failed:",
            error,
        )

        return None


def save_road_cache(cache_key, elements):
    clean_payload = {
        "elements": elements,
    }

    try:
        with get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO road_data_cache
                    (
                        cache_key,
                        payload,
                        updated_at
                    )
                    VALUES (%s, %s::jsonb, NOW())
                    ON CONFLICT (cache_key)
                    DO UPDATE SET
                        payload = EXCLUDED.payload,
                        updated_at = NOW()
                    """,
                    (
                        cache_key,
                        json.dumps(clean_payload),
                    ),
                )

    except Exception as error:
        print(
            "Road cache write failed:",
            error,
        )


# ============================================================
# ROAD NETWORK INTELLIGENCE
# ============================================================

@app.get("/api/road-data")
def get_road_data(
    lat: float = Query(
        ...,
        ge=-90,
        le=90,
    ),
    lon: float = Query(
        ...,
        ge=-180,
        le=180,
    ),
    radius: int = Query(...),
):
    validate_coordinates(
        lat,
        lon,
    )

    if radius not in {
        1500,
        3000,
        5000,
        10000,
    }:
        raise HTTPException(
            400,
            (
                "Radius must be 1500, 3000, "
                "5000 or 10000 metres"
            ),
        )

    cache_key = (
        f"{lat:.5f}:"
        f"{lon:.5f}:"
        f"{radius}"
    )

    cached = read_road_cache(
        cache_key,
        allow_stale=False,
    )

    if cached:
        return {
            "source": "cache",
            "radius_m": radius,
            "cache_updated_at": (
                cached["updated_at"].isoformat()
            ),
            "elements": cached["elements"],
            "note": (
                "Cached OpenStreetMap road-network geometry. "
                "Not a road-condition or traffic assessment."
            ),
        }

    query = f"""
        [out:json][timeout:30];
        way(around:{radius},{lat},{lon})
        ["highway"]["area"!="yes"];
        out tags geom;
    """

    last_error = None

    for endpoint in ROAD_ENDPOINTS:
        try:
            request = Request(
                endpoint,
                data=urlencode({
                    "data": query,
                }).encode("utf-8"),
                headers={
                    "Content-Type": (
                        "application/x-www-form-urlencoded"
                    ),
                    "User-Agent": (
                        "NEXUS-AI-Road-Intelligence/11.1"
                    ),
                    "Accept": "application/json",
                },
                method="POST",
            )

            with urlopen(
                request,
                timeout=45,
            ) as response:

                raw_data = response.read(
                    25 * 1024 * 1024
                )

            data = json.loads(
                raw_data.decode("utf-8")
            )

            if not isinstance(data, dict):
                raise ValueError(
                    "Invalid provider response"
                )

            if not isinstance(
                data.get("elements"),
                list,
            ):
                raise ValueError(
                    "Invalid provider response structure"
                )

            elements = validate_road_elements(
                data["elements"]
            )

            save_road_cache(
                cache_key,
                elements,
            )

            return {
                "source": "openstreetmap",
                "radius_m": radius,
                "elements": elements,
                "note": (
                    "OpenStreetMap road-network geometry only. "
                    "This does not detect road damage, traffic "
                    "conditions or road safety."
                ),
            }

        except HTTPError as error:
            last_error = (
                f"HTTP {error.code}"
            )

            print(
                f"Road provider HTTP error ({endpoint}):",
                error.code,
            )

        except Exception as error:
            last_error = str(error)

            print(
                f"Road provider failed ({endpoint}):",
                error,
            )

    stale_cache = read_road_cache(
        cache_key,
        allow_stale=True,
    )

    if stale_cache:
        return {
            "source": "stale_cache",
            "radius_m": radius,
            "cache_updated_at": (
                stale_cache["updated_at"].isoformat()
            ),
            "provider_status": "temporarily_unavailable",
            "elements": stale_cache["elements"],
            "note": (
                "Live road data providers were unavailable. "
                "Showing previously cached OpenStreetMap geometry. "
                "The cached data may be outdated."
            ),
        }

    print(
        "All road providers failed:",
        last_error,
    )

    raise HTTPException(
        503,
        {
            "detail": (
                "Road data providers are temporarily unavailable"
            ),
            "retryable": True,
        },
    )




