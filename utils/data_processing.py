"""Dataset inspection, target creation, and feature engineering utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


TARGET_CANDIDATES = [
    "congestion_level",
    "congestion_severity",
    "traffic_impact",
    "impact_level",
    "severity",
    "congestion",
    "delay_level",
    "jam_level",
]

LOCATION_CANDIDATES = ["junction", "corridor", "zone", "police_station", "address"]


def normalize_name(value: str) -> str:
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return re.sub(r"_+", "_", value).strip("_")


def load_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [normalize_name(col) for col in df.columns]
    return df


def find_first_existing(df: pd.DataFrame, names: Iterable[str]) -> Optional[str]:
    for name in names:
        col = normalize_name(name)
        if col in df.columns:
            return col
    return None


def detect_datetime_columns(df: pd.DataFrame) -> List[str]:
    detected = []
    for col in df.columns:
        if not any(hint in col for hint in ("date", "time", "datetime", "timestamp")):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
        if parsed.notna().mean() >= 0.15:
            detected.append(col)
    return detected


def inspect_dataset(df: pd.DataFrame) -> Dict[str, object]:
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    unique_values = {
        col: df[col].dropna().astype(str).unique()[:25].tolist()
        for col in categorical_cols
    }
    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().sort_values(ascending=False).to_dict(),
        "categorical_unique_values": unique_values,
        "summary_statistics": df.describe(include="all").transpose(),
        "datetime_columns": detect_datetime_columns(df),
    }


def compute_duration_hours(df: pd.DataFrame) -> Optional[pd.Series]:
    start_col = find_first_existing(df, ["start_datetime", "start_date", "created_date"])
    end_col = find_first_existing(
        df, ["end_datetime", "resolved_datetime", "closed_datetime", "modified_datetime"]
    )
    if not start_col or not end_col:
        return None
    start = pd.to_datetime(df[start_col], errors="coerce", utc=True)
    end = pd.to_datetime(df[end_col], errors="coerce", utc=True)
    duration = (end - start).dt.total_seconds() / 3600.0
    return duration.where(duration >= 0)


def identify_or_create_target(df: pd.DataFrame) -> Tuple[pd.Series, Dict[str, object]]:
    for candidate in TARGET_CANDIDATES:
        if candidate in df.columns and df[candidate].notna().mean() > 0.2:
            target = df[candidate].astype(str).str.strip()
            target = target.replace({"nan": np.nan}).fillna("Unknown")
            return target, {
                "name": candidate,
                "derived": False,
                "problem_type": "classification" if target.nunique() <= 20 else "regression",
                "reason": f"Selected existing column '{candidate}' because it directly represents congestion or impact.",
            }

    score = pd.Series(0.0, index=df.index)
    reasons = []

    closure_col = find_first_existing(df, ["requires_road_closure", "road_closure"])
    if closure_col:
        score += df[closure_col].astype(str).str.lower().isin(["true", "1", "yes", "y"]).astype(float) * 2.5
        reasons.append("road closure requirement")

    priority_col = find_first_existing(df, ["priority", "incident_priority"])
    if priority_col:
        priority = df[priority_col].astype(str).str.lower()
        score += priority.str.contains("high|critical|urgent").astype(float) * 2.0
        score += priority.str.contains("medium|moderate").astype(float)
        reasons.append("operational priority")

    event_col = find_first_existing(df, ["event_cause", "event_type", "event_category"])
    if event_col:
        severe = df[event_col].astype(str).str.lower().str.contains(
            "rally|procession|vip|accident|construction|congestion|festival|sports|public_event|water_logging"
        )
        score += severe.astype(float) * 1.5
        reasons.append("high-impact event keywords")

    status_col = find_first_existing(df, ["status"])
    if status_col:
        score += df[status_col].astype(str).str.lower().str.contains("active|open|ongoing").astype(float)
        reasons.append("active event status")

    duration = compute_duration_hours(df)
    if duration is not None and duration.notna().sum() >= 30:
        ranked = duration.fillna(duration.median()).clip(0, duration.quantile(0.95)).rank(method="first")
        score += pd.qcut(ranked, q=4, labels=[0, 0.5, 1.0, 1.5]).astype(float)
        reasons.append("event duration")

    if score.nunique() <= 2:
        score += df.index.to_series().rank(pct=True) * 0.01

    target = pd.qcut(score.rank(method="first"), q=4, labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]).astype(str)
    return target, {
        "name": "congestion_severity",
        "derived": True,
        "problem_type": "classification",
        "reason": "No explicit congestion column exists, so severity is derived from " + ", ".join(reasons) + ".",
    }


def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    lat1, lon1, lat2, lon2 = [pd.to_numeric(s, errors="coerce") for s in [lat1, lon1, lat2, lon2]]
    radius = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(a))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    primary_dt = find_first_existing(out, ["start_datetime", "created_date"]) or (
        detect_datetime_columns(out)[0] if detect_datetime_columns(out) else None
    )
    if primary_dt:
        dt = pd.to_datetime(out[primary_dt], errors="coerce", utc=True)
        out["event_hour"] = dt.dt.hour
        out["weekday"] = dt.dt.weekday
        out["month"] = dt.dt.month
        out["weekend_flag"] = dt.dt.weekday.isin([5, 6]).astype(int)
        out["peak_hour_flag"] = dt.dt.hour.isin([7, 8, 9, 17, 18, 19, 20]).astype(int)

    duration = compute_duration_hours(out)
    if duration is not None:
        out["event_duration_hours"] = duration
        out["event_duration_bucket"] = pd.cut(
            duration,
            bins=[-0.01, 2, 6, 12, 24, np.inf],
            labels=["short", "half_day", "day", "long", "extended"],
        ).astype(str)
    else:
        out["event_duration_hours"] = np.nan
        out["event_duration_bucket"] = "unknown"

    size_col = find_first_existing(out, ["event_size", "crowd_size", "expected_crowd", "attendees"])
    if size_col and pd.api.types.is_numeric_dtype(out[size_col]):
        size = pd.to_numeric(out[size_col], errors="coerce")
        out["crowd_size_bucket"] = pd.cut(
            size,
            bins=[-np.inf, 100, 1000, 5000, np.inf],
            labels=["small", "medium", "large", "mega"],
        ).astype(str)
    else:
        closure_col = find_first_existing(out, ["requires_road_closure"])
        priority_col = find_first_existing(out, ["priority"])
        proxy = pd.Series(0, index=out.index)
        if closure_col:
            proxy += out[closure_col].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
        if priority_col:
            proxy += out[priority_col].astype(str).str.lower().str.contains("high|critical").astype(int)
        out["crowd_size_bucket"] = np.select(
            [proxy == 0, proxy == 1, proxy >= 2],
            ["small", "medium", "large"],
            default="medium",
        )

    lat_col = find_first_existing(out, ["latitude"])
    lon_col = find_first_existing(out, ["longitude"])
    end_lat = find_first_existing(out, ["endlatitude", "end_latitude"])
    end_lon = find_first_existing(out, ["endlongitude", "end_longitude"])
    if lat_col and lon_col and end_lat and end_lon:
        out["event_spatial_span_km"] = haversine_km(out[lat_col], out[lon_col], out[end_lat], out[end_lon])

    out["traffic_density_indicator"] = 0.0
    if "requires_road_closure" in out.columns:
        out["traffic_density_indicator"] += out["requires_road_closure"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(float)
    out["traffic_density_indicator"] += out["event_duration_hours"].fillna(0).clip(0, 24) / 24.0

    return out.replace([np.inf, -np.inf], np.nan)


def add_historical_location_congestion(df: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    out = df.copy()
    severity_map = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
    y = target.astype(str).map(severity_map)
    if y.isna().all():
        y = pd.Series(pd.factorize(target.astype(str))[0], index=target.index)
    for col in LOCATION_CANDIDATES:
        if col in out.columns:
            mapping = pd.DataFrame({"key": out[col].astype(str), "target": y}).groupby("key")["target"].mean()
            out[f"historical_avg_congestion_by_{col}"] = out[col].astype(str).map(mapping)
    return out


def clean_model_features(df: pd.DataFrame, target_name: str = "congestion_severity") -> pd.DataFrame:
    drop_cols = [
        col
        for col in df.columns
        if col == "id"
        or col.endswith("_id")
        or col in {"description", "comment", "meta_data", "map_file", "route_path"}
        or (target_name in col and col != target_name)
    ]
    return df.drop(columns=drop_cols, errors="ignore")


def build_prediction_frame(raw_df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    engineered = engineer_features(raw_df)
    engineered = clean_model_features(engineered)
    for col in feature_columns:
        if col not in engineered.columns:
            engineered[col] = np.nan
    return engineered[feature_columns]
