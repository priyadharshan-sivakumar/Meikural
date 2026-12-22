from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

# Calibrated on V4 validation split (experiments/calibrate_gate.py):
# val 38/54 (70.4% cov, 92.1% sel acc, 5/8 errs caught); test 55/81 (67.9% cov, 94.5% sel acc, 6/9 errs caught)
DEFAULT_MIN_CONFIDENCE = 0.25
DEFAULT_MIN_MARGIN = 0.15
UNKNOWN_LABEL = "Unknown / Not in vocab"


@dataclass(frozen=True)
class GateResult:
    accepted: bool
    label: str
    confidence: float
    margin: float
    reason: str | None = None


def gate_predictions(
    predictions: Sequence[dict],
    min_conf: float = DEFAULT_MIN_CONFIDENCE,
    min_margin: float = DEFAULT_MIN_MARGIN,
    unknown_label: str = UNKNOWN_LABEL,
) -> GateResult:
    """Apply confidence + Top-1 vs Top-2 margin gating to sorted or unsorted predictions."""
    if not predictions:
        return GateResult(
            accepted=False,
            label=unknown_label,
            confidence=0.0,
            margin=0.0,
            reason="empty",
        )

    ranked = sorted(predictions, key=lambda p: float(p["confidence"]), reverse=True)
    top1_label = str(ranked[0]["label"])
    top1_conf = float(ranked[0]["confidence"])
    top2_conf = float(ranked[1]["confidence"]) if len(ranked) > 1 else 0.0
    margin = top1_conf - top2_conf

    if top1_conf < min_conf:
        return GateResult(
            accepted=False,
            label=unknown_label,
            confidence=top1_conf,
            margin=margin,
            reason="low_confidence",
        )
    if margin < min_margin:
        return GateResult(
            accepted=False,
            label=unknown_label,
            confidence=top1_conf,
            margin=margin,
            reason="low_margin",
        )
    return GateResult(
        accepted=True,
        label=top1_label,
        confidence=top1_conf,
        margin=margin,
        reason=None,
    )
