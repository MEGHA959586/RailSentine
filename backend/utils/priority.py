"""
Transparent, documented screening priority rules for RailwayInspectionAI.

IMPORTANT: This is a basic triage aid based on predicted class tier and model
confidence. It does NOT represent certified railway engineering safety risk,
crack depth/length measurement, or operational safety approval.
"""
from __future__ import annotations

from typing import Dict, Tuple


def classify_confidence_status(
    top1_prob: float,
    top2_prob: float,
    uncertain_threshold: float = 0.55,
    high_threshold: float = 0.80,
    margin_threshold: float = 0.12,
) -> Tuple[str, bool]:
    """Return (status_label, is_uncertain)."""
    margin = top1_prob - top2_prob
    if top1_prob < uncertain_threshold or margin < margin_threshold:
        return "Uncertain / Low Confidence", True
    if top1_prob >= high_threshold:
        return "High Confidence", False
    return "Moderate Confidence", False


def compute_inspection_priority(
    predicted_class: str,
    confidence: float,
    is_uncertain: bool,
    severity_tiers: Dict[str, str],
) -> Tuple[str, str]:
    """
    Documented screening triage rules:
    1. Uncertain / Low Confidence predictions -> 'Medium' (requires manual visual review;
       never auto-downgrade an uncertain frame to Low).
    2. High-tier defect classes (Cracks, Squats) with non-uncertain confidence -> 'High'
       for priority visual verification.
    3. Medium-tier defect classes (Spallings, Shellings, Grooves) -> 'Medium'.
    4. Low-tier classes (Flakings, Joints) with high/moderate confidence -> 'Low'
       routine monitoring.

    Note: Classification confidence alone cannot determine structural safety risk.
    """
    tier = severity_tiers.get(predicted_class, "Medium")
    if is_uncertain:
        return (
            "Medium",
            f"Prediction '{predicted_class}' ({confidence*100:.1f}%) is marked uncertain/low-confidence; flagged Medium for manual human verification.",
        )
    if tier == "High":
        return (
            "High",
            f"Predicted class '{predicted_class}' belongs to the High screening-tier (Cracks/Squats) with {confidence*100:.1f}% model score. Recommend prompt manual track inspection.",
        )
    if tier == "Medium":
        return (
            "Medium",
            f"Predicted class '{predicted_class}' belongs to the Medium screening-tier (Spallings/Shellings/Grooves) with {confidence*100:.1f}% model score. Queue for scheduled inspection.",
        )
    return (
        "Low",
        f"Predicted class '{predicted_class}' belongs to the Low screening-tier (Flakings/Joints) with {confidence*100:.1f}% model score. Routine visual monitoring advised.",
    )


def compute_video_overall_priority(frame_priorities: list[str], uncertain_ratio: float) -> Tuple[str, str]:
    """Summarize frame-level triage priorities without claiming tracking or safety certification."""
    if not frame_priorities:
        return "Low", "No frames were analyzed."
    high_cnt = frame_priorities.count("High")
    med_cnt = frame_priorities.count("Medium")
    total = len(frame_priorities)
    if high_cnt >= max(1, int(total * 0.10)):
        return (
            "High",
            f"{high_cnt}/{total} sampled frames ({100*high_cnt/total:.1f}%) triggered High screening priority. Prioritize manual review of those timestamps.",
        )
    if high_cnt > 0 or med_cnt >= max(1, int(total * 0.25)) or uncertain_ratio >= 0.40:
        return (
            "Medium",
            f"{high_cnt} High, {med_cnt} Medium, and {100*uncertain_ratio:.1f}% uncertain sampled frames. Manual visual review recommended.",
        )
    return (
        "Low",
        f"Most sampled frames ({frame_priorities.count('Low')}/{total}) were Low screening priority. Routine review advised.",
    )
