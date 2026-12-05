"""Human-readable labels for the fixed class vocabulary."""

from __future__ import annotations

DISPLAY_LABELS = {
    "authentic": "Authentic",
    "ai_generated": "AI-generated",
    "manipulated": "Manipulated",
}


def display_label(label: str) -> str:
    return DISPLAY_LABELS.get(label, label.replace("_", " ").title())
