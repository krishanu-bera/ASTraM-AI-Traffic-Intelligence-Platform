"""ASTraM AI Traffic Intelligence Platform."""

from __future__ import annotations

from datetime import date, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from train_model import train
from utils.data_processing import (
    build_prediction_frame,
    engineer_features,
    find_first_existing,
    identify_or_create_target,
    inspect_dataset,
    load_dataset,
)
from utils.recommendations import generate_ai_plan, resource_recommendation
from utils.visualization import build_heatmap, event_type_chart, monthly_trend, peak_hour_chart, top_locations_chart


DATA_PATH = Path("data/Astram event data_anonymized.csv")
MODEL_PATH = Path("models/congestion_model.pkl")
FEEDBACK_PATH = Path("data/post_event_feedback.csv")


st.set_page_config(
    page_title="ASTraM AI Traffic Intelligence Platform",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css(dark_mode: bool) -> None:
    bg = "#0F172A" if dark_mode else "#F8FAFC"
    card = "#1E293B" if dark_mode else "#FFFFFF"
    text = "#F8FAFC" if dark_mode else "#0F172A"
    muted = "#94A3B8" if dark_mode else "#475569"
    border = "rgba(148,163,184,.22)" if dark_mode else "rgba(15,23,42,.10)"
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at top left, rgba(59,130,246,.22), transparent 32%),
                        linear-gradient(135deg, {bg}, {bg});
            color: {text};
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0F172A, #111827);
            border-right: 1px solid rgba(255,255,255,.08);
        }}
        h1, h2, h3, h4, p, label, span {{ color: {text}; }}
        .hero {{
            padding: 26px 30px;
            border: 1px solid {border};
            border-radius: 22px;
            background: linear-gradient(135deg, rgba(37,99,235,.22), rgba(14,165,233,.10)), {card};
            box-shadow: 0 22px 60px rgba(2,6,23,.18);
        }}
        .hero h1 {{ font-size: 2.5rem; margin: 0; letter-spacing: 0; }}
        .hero p {{ color: {muted}; margin: 8px 0 0 0; font-size: 1.05rem; }}
        .metric-card {{
            padding: 20px;
            border-radius: 18px;
            background: rgba(255,255,255,.08);
            border: 1px solid {border};
            box-shadow: 0 14px 38px rgba(2,6,23,.16);
        }}
        .metric-card .label {{ color: {muted}; font-size: .82rem; text-transform: uppercase; letter-spacing: .08em; }}
        .metric-card .value {{ color: {text}; font-size: 2rem; font-weight: 800; margin-top: 6px; }}
        .risk-badge {{
            display: inline-block;
            padding: 8px 14px;
            border-radius: 999px;
            color: white;
            font-weight: 800;
            letter-spacing: .04em;
        }}
        .panel {{
            padding: 20px;
            border-radius: 18px;
            background: {card};
            border: 1px solid {border};
            box-shadow: 0 16px 42px rgba(2,6,23,.14);
        }}
        .stButton>button {{
            border: 0;
            border-radius: 12px;
            padding: .75rem 1rem;
            color: white;
            font-weight: 800;
            background: linear-gradient(135deg, #2563EB, #0EA5E9);
            box-shadow: 0 12px 26px rgba(37,99,235,.28);
        }}
        div[data-testid="stDataFrame"] {{
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid {border};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_resource(show_spinner="Training or loading congestion model...")
def get_model_bundle():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as exc:
            st.warning(
                "The saved model was built in a different Python environment, "
                "so the app is retraining it for this deployment."
            )
            st.caption(f"Model reload detail: {type(exc).__name__}")
    train(DATA_PATH, MODEL_PATH.parent, n_iter=2)
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_app_frame():
    df = get_data()
    target, target_info = identify_or_create_target(df)
    engineered = engineer_features(df)
    app_df = engineered.copy()
    app_df["congestion_severity"] = target.values
    return app_df, target_info


def risk_color(risk: str) -> str:
    return {"LOW": "#22C55E", "MEDIUM": "#F59E0B", "HIGH": "#EF4444", "CRITICAL": "#111827"}.get(str(risk).upper(), "#2563EB")


def metric_card(label: str, value: str, suffix: str = "") -> None:
    st.markdown(
        f"<div class='metric-card'><div class='label'>{label}</div><div class='value'>{value}{suffix}</div></div>",
        unsafe_allow_html=True,
    )


def title_block() -> None:
    st.markdown(
        """
        <div class='hero'>
            <h1>ASTraM AI Traffic Intelligence Platform</h1>
            <p>Predict • Prevent • Optimize Traffic Congestion</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar() -> tuple[str, bool]:
    st.sidebar.markdown("## ASTraM Command")
    dark_mode = st.sidebar.toggle("Dark Mode", value=True)
    page = st.sidebar.radio(
        "Navigate",
        ["Home", "Predict Event Impact", "Analytics", "Traffic Heatmap", "Historical Events", "Post Event Learning"],
    )
    st.sidebar.caption("AI-powered smart traffic operations center")
    return page, dark_mode


def home_page(df: pd.DataFrame, bundle: dict) -> None:
    title_block()
    total_events = len(df)
    severity_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
    avg_congestion = df["congestion_severity"].map(severity_order).mean()
    high_risk = df["congestion_severity"].isin(["HIGH", "CRITICAL"]).sum()
    active_col = find_first_existing(df, ["status"])
    active = int(df[active_col].astype(str).str.lower().str.contains("active|open|ongoing").sum()) if active_col else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Events", f"{total_events:,}")
    with c2:
        metric_card("Average Congestion", f"{avg_congestion:.2f}")
    with c3:
        metric_card("High Risk Events", f"{high_risk:,}")
    with c4:
        metric_card("Active Predictions", f"{active:,}")

    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        fig = event_type_chart(df, "congestion_severity")
        if fig:
            fig.update_layout(height=410, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        counts = df["congestion_severity"].value_counts().reset_index()
        counts.columns = ["risk", "events"]
        fig = px.pie(counts, values="events", names="risk", hole=0.58, title="Congestion Overview")
        fig.update_layout(height=410, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent Events")
    cols = [col for col in ["event_cause", "event_type", "junction", "corridor", "zone", "status", "congestion_severity"] if col in df.columns]
    st.dataframe(df[cols].tail(12), use_container_width=True, hide_index=True)
    st.caption(f"Current model: {bundle.get('best_model_name', 'Model loaded')}")


def options(df: pd.DataFrame, col: str, fallback: list[str]) -> list[str]:
    if col in df.columns:
        vals = sorted(df[col].dropna().astype(str).unique().tolist())
        return vals[:200] if vals else fallback
    return fallback


def predict_page(df: pd.DataFrame, bundle: dict) -> None:
    title_block()
    st.subheader("Predict Event Impact")
    event_col = find_first_existing(df, ["event_cause", "event_type"]) or "event_cause"
    location_col = find_first_existing(df, ["junction", "corridor", "zone", "police_station"]) or "junction"

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            event_type = st.selectbox("Event Type", options(df, event_col, ["public_event", "construction", "procession"]))
            crowd_size = st.number_input("Crowd Size", min_value=0, max_value=250000, value=1500, step=100)
        with c2:
            location = st.selectbox("Location", options(df, location_col, ["Central Zone"]))
            duration = st.number_input("Event Duration (hours)", min_value=0.25, max_value=96.0, value=4.0, step=0.25)
        with c3:
            event_date = st.date_input("Date", value=date.today())
            event_time = st.time_input("Time", value=time(18, 0))
            road_closure = st.toggle("Requires Road Closure", value=False)
        submitted = st.form_submit_button("Predict Impact")

    if submitted:
        sample = {}
        for col in df.columns:
            if col in ["congestion_severity"]:
                continue
            sample[col] = df[col].dropna().iloc[0] if df[col].notna().any() else np.nan
        sample[event_col] = event_type
        sample[location_col] = location
        sample["requires_road_closure"] = road_closure
        sample["start_datetime"] = pd.Timestamp.combine(event_date, event_time)
        sample["end_datetime"] = sample["start_datetime"] + pd.to_timedelta(duration, unit="h")
        sample["event_size"] = crowd_size

        raw = pd.DataFrame([sample])
        X = build_prediction_frame(raw, bundle["feature_columns"])
        pred_encoded = bundle["model"].predict(X)
        risk = bundle["label_encoder"].inverse_transform(pred_encoded)[0]
        probability = 0.0
        if hasattr(bundle["model"], "predict_proba"):
            probability = float(bundle["model"].predict_proba(X).max())
        rec = resource_recommendation(risk, probability)
        plan = generate_ai_plan({event_col: event_type, location_col: location}, risk, probability)

        st.markdown(
            f"<span class='risk-badge' style='background:{risk_color(risk)}'>{risk}</span>",
            unsafe_allow_html=True,
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Congestion Risk", f"{probability * 100:.1f}", "%")
        with c2:
            metric_card("Expected Delay", f"{rec['delay_minutes']}", " min")
        with c3:
            metric_card("Officers", str(rec["officers"]))
        with c4:
            metric_card("Barricades", str(rec["barricades"]))
        st.markdown(
            f"<div class='panel'><h3>AI Traffic Plan</h3><p>{plan}</p></div>",
            unsafe_allow_html=True,
        )
        st.session_state["last_prediction"] = {
            "event_type": event_type,
            "location": location,
            "predicted_congestion": risk,
            "probability": probability,
            **rec,
            "ai_plan": plan,
        }


def analytics_page(df: pd.DataFrame) -> None:
    title_block()
    st.subheader("Analytics")
    tabs = st.tabs(["Event Impact", "Trends", "Locations", "Peak Hours"])
    charts = [
        event_type_chart(df, "congestion_severity"),
        monthly_trend(df, "congestion_severity"),
        top_locations_chart(df, "congestion_severity"),
        peak_hour_chart(df, "congestion_severity"),
    ]
    for tab, fig in zip(tabs, charts):
        with tab:
            if fig:
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", height=520)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("This chart needs columns that are not present in the dataset.")


def heatmap_page(df: pd.DataFrame) -> None:
    title_block()
    st.subheader("Traffic Heatmap")
    fmap = build_heatmap(df, "congestion_severity")
    if fmap:
        st_folium(fmap, width=None, height=660)
    else:
        st.warning("Latitude and longitude columns are required for the command-center map.")


def historical_page(df: pd.DataFrame) -> None:
    title_block()
    st.subheader("Historical Events")
    event_col = find_first_existing(df, ["event_cause", "event_type"])
    location_col = find_first_existing(df, ["junction", "corridor", "zone", "police_station"])
    filtered = df.copy()
    c1, c2, c3 = st.columns(3)
    with c1:
        if event_col:
            picked = st.multiselect("Event Type", options=options(df, event_col, []))
            if picked:
                filtered = filtered[filtered[event_col].astype(str).isin(picked)]
    with c2:
        if location_col:
            picked = st.multiselect("Location", options=options(df, location_col, []))
            if picked:
                filtered = filtered[filtered[location_col].astype(str).isin(picked)]
    with c3:
        risk = st.multiselect("Risk", ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
        if risk:
            filtered = filtered[filtered["congestion_severity"].isin(risk)]

    metric_card("Filtered Events", f"{len(filtered):,}")
    st.dataframe(filtered.head(500), use_container_width=True, hide_index=True)
    st.download_button("Download CSV", filtered.to_csv(index=False), "historical_events_filtered.csv", "text/csv")


def post_event_page() -> None:
    title_block()
    st.subheader("Post Event Learning")
    last = st.session_state.get("last_prediction", {})
    with st.form("feedback"):
        c1, c2, c3 = st.columns(3)
        with c1:
            predicted = st.selectbox(
                "Predicted Congestion",
                ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
                index=["LOW", "MEDIUM", "HIGH", "CRITICAL"].index(last.get("predicted_congestion", "MEDIUM")),
            )
        with c2:
            actual = st.selectbox("Actual Congestion", ["LOW", "MEDIUM", "HIGH", "CRITICAL"], index=1)
        with c3:
            event_ref = st.text_input("Event Reference", value=str(last.get("event_type", "")))
        notes = st.text_area("Learning Notes", placeholder="What happened on ground? What should the next deployment adjust?")
        submitted = st.form_submit_button("Save Feedback")

    if submitted:
        severity = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        error = abs(severity[actual] - severity[predicted])
        accuracy = max(0, 1 - error / 3)
        row = pd.DataFrame(
            [
                {
                    "event_reference": event_ref,
                    "predicted_congestion": predicted,
                    "actual_congestion": actual,
                    "error": error,
                    "accuracy": accuracy,
                    "notes": notes,
                    "created_at": pd.Timestamp.now(),
                }
            ]
        )
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        if FEEDBACK_PATH.exists():
            row.to_csv(FEEDBACK_PATH, mode="a", header=False, index=False)
        else:
            row.to_csv(FEEDBACK_PATH, index=False)
        st.success(f"Feedback saved. Learning accuracy for this event: {accuracy:.0%}")

    if FEEDBACK_PATH.exists():
        st.dataframe(pd.read_csv(FEEDBACK_PATH).tail(50), use_container_width=True, hide_index=True)


def main() -> None:
    page, dark_mode = sidebar()
    inject_css(dark_mode)
    df, target_info = get_app_frame()
    bundle = get_model_bundle()

    with st.sidebar.expander("Dataset Intelligence", expanded=False):
        info = inspect_dataset(get_data())
        st.write(f"Rows: {info['shape'][0]:,}")
        st.write(f"Columns: {info['shape'][1]:,}")
        st.write(f"Target: {target_info['name']}")
        st.caption(target_info["reason"])

    if page == "Home":
        home_page(df, bundle)
    elif page == "Predict Event Impact":
        predict_page(df, bundle)
    elif page == "Analytics":
        analytics_page(df)
    elif page == "Traffic Heatmap":
        heatmap_page(df)
    elif page == "Historical Events":
        historical_page(df)
    elif page == "Post Event Learning":
        post_event_page()


if __name__ == "__main__":
    main()
