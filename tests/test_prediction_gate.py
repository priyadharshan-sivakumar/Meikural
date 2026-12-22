import pytest

from prediction_gate import UNKNOWN_LABEL, gate_predictions


def test_accepts_confident_separated_prediction():
    preds = [
        {"label": "water", "confidence": 0.68},
        {"label": "drink", "confidence": 0.14},
    ]
    res = gate_predictions(preds)
    assert res.accepted is True
    assert res.label == "water"
    assert res.confidence == pytest.approx(0.68)
    assert res.margin == pytest.approx(0.54)
    assert res.reason is None


def test_rejects_low_confidence():
    preds = [
        {"label": "friend", "confidence": 0.22},
        {"label": "market", "confidence": 0.04},
    ]
    res = gate_predictions(preds)
    assert res.accepted is False
    assert res.label == UNKNOWN_LABEL
    assert res.reason == "low_confidence"


def test_accepts_moderate_confidence_with_wide_margin():
    preds = [
        {"label": "friend", "confidence": 0.38},
        {"label": "market", "confidence": 0.10},
    ]
    res = gate_predictions(preds)
    assert res.accepted is True
    assert res.label == "friend"
    assert res.margin == pytest.approx(0.28)


def test_rejects_small_top1_top2_margin():
    preds = [
        {"label": "father", "confidence": 0.50},
        {"label": "mother", "confidence": 0.42},
    ]
    res = gate_predictions(preds)
    assert res.accepted is False
    assert res.label == UNKNOWN_LABEL
    assert res.margin == pytest.approx(0.08)
    assert res.reason == "low_margin"


def test_handles_empty_and_unsorted_inputs():
    assert gate_predictions([]).reason == "empty"

    unsorted = [
        {"label": "no", "confidence": 0.12},
        {"label": "yes", "confidence": 0.72},
    ]
    res = gate_predictions(unsorted)
    assert res.accepted is True
    assert res.label == "yes"


def test_boundary_passes_on_exact_thresholds():
    preds = [
        {"label": "hello", "confidence": 0.50},
        {"label": "please", "confidence": 0.25},
    ]
    res = gate_predictions(preds, min_conf=0.50, min_margin=0.25)
    assert res.accepted is True
    assert res.label == "hello"
