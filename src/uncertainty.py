"""Flag predictions the model is not confident about."""
from dataclasses import dataclass

# Plausible ranges for numeric inputs; outside them the model is extrapolating.
PLAUSIBLE = {"BMI": (12, 70), "MentHlth": (0, 30), "PhysHlth": (0, 30)}


@dataclass
class Uncertainty:
    uncertain: bool
    reasons: list
    confidence: float  # 0 = right on the decision threshold, 1 = far from it


def assess_uncertainty(proba: float, row: dict, threshold: float, margin: float = 0.05) -> Uncertainty:
    reasons = []
    if abs(proba - threshold) <= margin:
        reasons.append(f"Predicted risk {proba:.0%} is close to the decision threshold ({threshold:.0%}).")
    for f, (lo, hi) in PLAUSIBLE.items():
        v = row.get(f)
        if v is not None and not lo <= v <= hi:
            reasons.append(f"{f}={v} is outside the plausible range ({lo}-{hi}).")
    # distance from the threshold, scaled by the room available on that side of it
    room = threshold if proba < threshold else 1 - threshold
    conf = min(1.0, abs(proba - threshold) / room)
    return Uncertainty(bool(reasons), reasons, round(conf, 3))
