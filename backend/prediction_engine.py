"""NEXUS AI â€” Environmental Risk Outlook Engine.

Transparent screening model combining Open-Meteo forecast signals with the
spatial and recent frequency of community reports. Scores are NOT calibrated
probabilities and are not official disaster warnings.
"""
from __future__ import annotations
import math
from datetime import datetime, timezone, timedelta
from typing import Any

ENGINE_NAME = "NEXUS AI Environmental Risk Outlook Engine"
ENGINE_VERSION = "1.0.0"


def _num(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _distance_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _level(score):
    if score >= 75: return "Very High"
    if score >= 50: return "High"
    if score >= 25: return "Moderate"
    return "Low"


def build_risk_outlook(reports: list[dict], latitude: float, longitude: float,
                       forecast: dict, radius_km: float = 5.0) -> dict:
    now = datetime.now(timezone.utc)
    nearby = []
    recent7 = []
    for report in reports:
        lat = _num(report.get("lat", report.get("latitude")))
        lon = _num(report.get("lng", report.get("longitude")))
        if lat is None or lon is None:
            continue
        distance = _distance_km(latitude, longitude, lat, lon)
        if distance <= radius_km:
            nearby.append((report, distance))
            stamp = report.get("created_at") or report.get("submitted_at")
            try:
                dt = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
                if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
                if now - dt.astimezone(timezone.utc) <= timedelta(days=7): recent7.append(report)
            except Exception:
                pass

    data = forecast.get("data") if isinstance(forecast, dict) else {}
    data = data if isinstance(data, dict) else {}
    current = data.get("current") or {}
    daily = data.get("daily") or {}
    rain_values = [_num(x) for x in (daily.get("precipitation_sum") or [])]
    rain_values = [x for x in rain_values if x is not None]
    rain_probability = [_num(x) for x in (daily.get("precipitation_probability_max") or [])]
    rain_probability = [x for x in rain_probability if x is not None]
    max_temps = [_num(x) for x in (daily.get("temperature_2m_max") or [])]
    max_temps = [x for x in max_temps if x is not None]
    max_rain = max(rain_values, default=None)
    max_probability = max(rain_probability, default=None)
    max_temp = max(max_temps, default=_num(current.get("temperature_2m")))

    issues = [str(x[0].get("issue") or "").lower() for x in nearby]
    water_reports = sum(any(k in issue for k in ("waterlog", "flood")) for issue in issues)
    heat_reports = sum(any(k in issue for k in ("heat", "temperature")) for issue in issues)
    report_count = len(nearby)
    recent_count = len(recent7)

    # Interpretable screening scores; weights are heuristic, not trained probabilities.
    rain_component = min(40.0, (max_rain or 0.0) / 50.0 * 40.0)
    probability_component = min(20.0, (max_probability or 0.0) / 100.0 * 20.0)
    water_history_component = min(25.0, water_reports / 8.0 * 25.0)
    recent_component = min(15.0, recent_count / 6.0 * 15.0)
    flood_score = round(min(100.0, rain_component + probability_component + water_history_component + recent_component), 1)

    heat_component = min(55.0, max(0.0, ((max_temp or 0.0) - 30.0) * 3.5))
    heat_history_component = min(25.0, heat_reports / 8.0 * 25.0)
    heat_recent_component = min(20.0, recent_count / 6.0 * 20.0)
    heat_score = round(min(100.0, heat_component + heat_history_component + heat_recent_component), 1)

    signals = {
        "waterlogging_flooding": {
            "risk_score": flood_score, "risk_level": _level(flood_score),
            "drivers": [
                {"signal": "maximum_daily_forecast_rainfall_mm", "value": max_rain},
                {"signal": "maximum_forecast_precipitation_probability_percent", "value": max_probability},
                {"signal": "nearby_historical_waterlogging_or_flood_reports", "value": water_reports},
                {"signal": "nearby_reports_in_last_7_days", "value": recent_count},
            ],
        },
        "extreme_heat": {
            "risk_score": heat_score, "risk_level": _level(heat_score),
            "drivers": [
                {"signal": "maximum_forecast_daily_temperature_celsius", "value": max_temp},
                {"signal": "nearby_historical_heat_reports", "value": heat_reports},
                {"signal": "nearby_reports_in_last_7_days", "value": recent_count},
            ],
        },
    }
    return {
        "success": True, "feature": ENGINE_NAME, "engine_version": ENGINE_VERSION,
        "location": {"latitude": latitude, "longitude": longitude, "radius_km": radius_km},
        "forecast_provider": forecast.get("provider", "Open-Meteo"),
        "forecast_source": forecast.get("source", "unknown"),
        "forecast_window_days": len(daily.get("time") or []),
        "community_data": {"nearby_reports": report_count, "reports_last_7_days": recent_count,
                           "nearby_waterlogging_flood_reports": water_reports, "nearby_heat_reports": heat_reports},
        "risk_outlook": signals,
        "method": "Heuristic multi-signal screening using forecast rainfall/temperature and nearby report patterns. Scores are not calibrated probabilities.",
        "limitations": [
            "Community reports may be incomplete, delayed, duplicated or unverified.",
            "Weather forecasts are not local drainage, river-level or ground-sensor measurements.",
            "This outlook does not predict a specific disaster or replace official alerts.",
            "Insufficient local reports or missing forecast fields can materially reduce reliability."
        ],
        "human_review_required": True,
        "official_warning": False,
        "generated_at": now.isoformat(),
    }

