"""Operational recommendation engine for traffic deployment planning."""

from __future__ import annotations

from typing import Dict


def normalize_risk(value: str) -> str:
    risk = str(value).upper()
    if "CRITICAL" in risk:
        return "CRITICAL"
    if "HIGH" in risk:
        return "HIGH"
    if "MEDIUM" in risk or "MODERATE" in risk:
        return "MEDIUM"
    return "LOW"


def resource_recommendation(risk: str, probability: float = 0.0) -> Dict[str, object]:
    risk = normalize_risk(risk)
    boost = 1 if probability >= 0.82 else 0
    table = {
        "LOW": {
            "officers": 5 + boost,
            "barricades": 2,
            "diversions": 0,
            "delay_minutes": 8,
            "action": "Monitor flow, place light channelization, keep advisory route ready.",
        },
        "MEDIUM": {
            "officers": 15 + 2 * boost,
            "barricades": 8 + boost,
            "diversions": 1,
            "delay_minutes": 18,
            "action": "Deploy extra personnel at approaches and activate standby diversion.",
        },
        "HIGH": {
            "officers": 30 + 4 * boost,
            "barricades": 20 + 2 * boost,
            "diversions": 3,
            "delay_minutes": 35,
            "action": "Control access roads, pre-position diversion teams, and publish alerts.",
        },
        "CRITICAL": {
            "officers": 50 + 5 * boost,
            "barricades": 30 + 3 * boost,
            "diversions": 5,
            "delay_minutes": 55,
            "action": "Emergency deployment with full command supervision and live diversions.",
        },
    }
    rec = table[risk].copy()
    rec["risk_category"] = risk
    return rec


def generate_ai_plan(event_details: Dict[str, object], risk: str, probability: float) -> str:
    rec = resource_recommendation(risk, probability)
    location = event_details.get("junction") or event_details.get("corridor") or event_details.get("zone") or "the event zone"
    event_type = event_details.get("event_cause") or event_details.get("event_type") or "event"
    reduction = {"LOW": 10, "MEDIUM": 18, "HIGH": 28, "CRITICAL": 35}[rec["risk_category"]]
    return (
        f"Deploy {rec['officers']} officers near {location} for the {event_type}. "
        f"Install {rec['barricades']} barricades around key intersections and assign "
        f"{rec['diversions']} diversion corridor(s). {rec['action']} "
        f"Expected congestion reduction: {reduction}%."
    )
