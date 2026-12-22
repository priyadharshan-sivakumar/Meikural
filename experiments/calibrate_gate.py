from pathlib import Path

import joblib
import numpy as np

from prediction_gate import DEFAULT_MIN_CONFIDENCE, DEFAULT_MIN_MARGIN
from signova_features import transform_sequences

DATA_FILE = Path("data/processed/signova_sequences_v5.npz")
MODEL_FILE = Path("models/signova_et_v5.pkl")


def evaluate_gate(probs, y_true, classes, min_conf, min_margin):
    order = np.argsort(probs, axis=1)[:, ::-1]
    top1_idx = order[:, 0]
    top2_idx = order[:, 1]
    top1_prob = probs[np.arange(len(probs)), top1_idx]
    margin = top1_prob - probs[np.arange(len(probs)), top2_idx]

    preds = np.array([str(classes[i]) for i in top1_idx])
    correct = preds == y_true
    accepted = (top1_prob >= min_conf) & (margin >= min_margin)

    n = len(y_true)
    n_acc = int(accepted.sum())
    n_err_total = int((~correct).sum())
    n_err_caught = int((~correct & ~accepted).sum())
    sel_acc = float((correct & accepted).sum() / n_acc * 100) if n_acc else 0.0

    return {
        "min_conf": min_conf,
        "min_margin": min_margin,
        "accepted": n_acc,
        "total": n,
        "coverage_pct": n_acc / n * 100 if n else 0.0,
        "sel_acc_pct": sel_acc,
        "err_caught": n_err_caught,
        "err_total": n_err_total,
    }


def summarize_scores(name, probs, y_true, classes):
    order = np.argsort(probs, axis=1)[:, ::-1]
    top1_idx = order[:, 0]
    top2_idx = order[:, 1]
    top1_prob = probs[np.arange(len(probs)), top1_idx]
    margin = top1_prob - probs[np.arange(len(probs)), top2_idx]
    preds = np.array([str(classes[i]) for i in top1_idx])
    correct = preds == y_true

    print(f"\n=== Score Distribution: {name} (n={len(y_true)}, raw acc={correct.mean()*100:.2f}%) ===")
    for label, mask in [("Correct", correct), ("Wrong", ~correct)]:
        if not mask.any():
            print(f"  {label:<7}: none")
            continue
        c_p = np.percentile(top1_prob[mask], [0, 10, 50, 90])
        m_p = np.percentile(margin[mask], [0, 10, 50, 90])
        print(
            f"  {label:<7} (n={int(mask.sum()):2d}) | "
            f"top1 min/p10/med/p90: {c_p[0]:.2f}/{c_p[1]:.2f}/{c_p[2]:.2f}/{c_p[3]:.2f} | "
            f"margin: {m_p[0]:.2f}/{m_p[1]:.2f}/{m_p[2]:.2f}/{m_p[3]:.2f}"
        )


def print_row(tag, r):
    print(
        f"{tag:<20} | conf>={r['min_conf']:.2f} m>={r['min_margin']:.2f} | "
        f"acc={r['accepted']:2d}/{r['total']:2d} ({r['coverage_pct']:5.1f}%) | "
        f"sel_acc={r['sel_acc_pct']:5.1f}% | "
        f"errs_caught={r['err_caught']}/{r['err_total']}"
    )


def main():
    artifact = joblib.load(MODEL_FILE)
    model = artifact["model"]
    classes = list(artifact["classes"])

    data = np.load(DATA_FILE)
    X, y, splits = data["X"], data["y"], data["splits"]
    y_str = np.array([str(v) for v in y])

    is_v4 = data["is_v4_base"] if "is_v4_base" in data.files else np.ones(len(y), dtype=bool)
    va_mask = is_v4 & (splits == "validation")
    te_mask = is_v4 & (splits == "test")

    X_va = np.vstack([transform_sequences(seq) for seq in X[va_mask]])
    X_te = np.vstack([transform_sequences(seq) for seq in X[te_mask]])

    p_va = model.predict_proba(X_va)
    p_te = model.predict_proba(X_te)

    summarize_scores("Validation", p_va, y_str[va_mask], classes)
    summarize_scores("Test", p_te, y_str[te_mask], classes)

    # Sweep fine grid on validation only (avoid tuning on test)
    grid = []
    for c in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for m in (0.00, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
            grid.append(evaluate_gate(p_va, y_str[va_mask], classes, c, m))

    # Pick highest selective accuracy among configs keeping >= 65% of validation clips;
    # break ties by coverage, then higher confidence floor
    viable = [r for r in grid if r["coverage_pct"] >= 65.0]
    best = sorted(
        viable,
        key=lambda r: (r["sel_acc_pct"], r["coverage_pct"], r["min_conf"]),
        reverse=True,
    )[0]

    print("\n=== Validation Comparison ===")
    print_row("v1.0.0 baseline", evaluate_gate(p_va, y_str[va_mask], classes, 0.25, 0.00))
    print_row(
        "Current default",
        evaluate_gate(p_va, y_str[va_mask], classes, DEFAULT_MIN_CONFIDENCE, DEFAULT_MIN_MARGIN),
    )
    print_row("Best val (>=65% cov)", best)

    print("\n=== Held-Out Test Check (tuned on val) ===")
    print_row("v1.0.0 baseline", evaluate_gate(p_te, y_str[te_mask], classes, 0.25, 0.00))
    print_row(
        "Current default",
        evaluate_gate(p_te, y_str[te_mask], classes, DEFAULT_MIN_CONFIDENCE, DEFAULT_MIN_MARGIN),
    )
    print_row("Best val (>=65% cov)", evaluate_gate(p_te, y_str[te_mask], classes, best["min_conf"], best["min_margin"]))


if __name__ == "__main__":
    main()
