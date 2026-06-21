"""Plotly and Folium visualization helpers."""

from __future__ import annotations

import folium
import pandas as pd
import plotly.express as px
from folium.plugins import MarkerCluster

from utils.data_processing import find_first_existing


RISK_COLORS = {
    "LOW": "#22C55E",
    "MEDIUM": "#F59E0B",
    "HIGH": "#EF4444",
    "CRITICAL": "#111827",
}


def event_type_chart(df: pd.DataFrame, target_col: str):
    event_col = find_first_existing(df, ["event_cause", "event_type"])
    if not event_col:
        return None
    grouped = df.groupby([event_col, target_col]).size().reset_index(name="events")
    return px.bar(
        grouped,
        x=event_col,
        y="events",
        color=target_col,
        color_discrete_map=RISK_COLORS,
        title="Event Type vs Congestion",
    )


def monthly_trend(df: pd.DataFrame, target_col: str):
    if "month" not in df.columns:
        return None
    severity = {risk: i for i, risk in enumerate(["LOW", "MEDIUM", "HIGH", "CRITICAL"])}
    work = df.copy()
    work["severity_score"] = work[target_col].astype(str).str.upper().map(severity)
    grouped = work.groupby("month", as_index=False)["severity_score"].mean()
    return px.line(grouped, x="month", y="severity_score", markers=True, title="Monthly Congestion Trend")


def peak_hour_chart(df: pd.DataFrame, target_col: str):
    if "event_hour" not in df.columns:
        return None
    grouped = df.groupby(["event_hour", target_col]).size().reset_index(name="events")
    return px.bar(
        grouped,
        x="event_hour",
        y="events",
        color=target_col,
        color_discrete_map=RISK_COLORS,
        title="Peak Hour Analysis",
    )


def top_locations_chart(df: pd.DataFrame, target_col: str):
    loc_col = find_first_existing(df, ["junction", "corridor", "zone", "police_station"])
    if not loc_col:
        return None
    severity = {risk: i for i, risk in enumerate(["LOW", "MEDIUM", "HIGH", "CRITICAL"])}
    work = df.copy()
    work["severity_score"] = work[target_col].astype(str).str.upper().map(severity)
    grouped = (
        work.groupby(loc_col, as_index=False)
        .agg(avg_congestion=("severity_score", "mean"), events=(target_col, "size"))
        .sort_values(["avg_congestion", "events"], ascending=False)
        .head(15)
    )
    return px.bar(grouped, x="avg_congestion", y=loc_col, color="events", orientation="h", title="Top Congested Locations")


def build_heatmap(df: pd.DataFrame, target_col: str):
    lat_col = find_first_existing(df, ["latitude"])
    lon_col = find_first_existing(df, ["longitude"])
    if not lat_col or not lon_col:
        return None
    points = df[[lat_col, lon_col, target_col]].dropna().copy()
    points[lat_col] = pd.to_numeric(points[lat_col], errors="coerce")
    points[lon_col] = pd.to_numeric(points[lon_col], errors="coerce")
    points = points.dropna().head(1200)
    if points.empty:
        return None
    center = [points[lat_col].median(), points[lon_col].median()]
    fmap = folium.Map(location=center, zoom_start=11, tiles="CartoDB dark_matter")
    cluster = MarkerCluster(name="Event impact").add_to(fmap)
    for _, row in points.iterrows():
        risk = str(row[target_col]).upper()
        color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red", "CRITICAL": "black"}.get(risk, "blue")
        folium.CircleMarker(
            location=[row[lat_col], row[lon_col]],
            radius=7,
            color=color,
            fill=True,
            fill_opacity=0.78,
            popup=f"{risk} congestion",
        ).add_to(cluster)
    legend = """
    <div style='position: fixed; bottom: 30px; left: 30px; z-index: 9999; padding: 14px 16px;
    background: rgba(15,23,42,.9); color: white; border-radius: 12px; font-size: 14px;'>
    <b>Congestion Risk</b><br>
    <span style='color:#22C55E'>●</span> Low<br>
    <span style='color:#F59E0B'>●</span> Medium<br>
    <span style='color:#EF4444'>●</span> High<br>
    <span style='color:#111827'>●</span> Critical
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(legend))
    return fmap
