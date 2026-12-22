import argparse
import csv
import io
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, f1_score

from signova_features import transform_sequences

DATA_FILE = Path("data/processed/signova_sequences_v5.npz")
V4_MODEL = Path("models/signova_et_v4.pkl")
OUT_MODEL = Path("models/signova_et_v5.pkl")
RESULTS_CSV = Path("data/processed/v5_experiment_results.csv")

CONF_TH = 0.25
MARGIN_TH = 0.15
BOOST_CLASSES = ("thank you", "friend", "school", "hello", "market")


def gate_stats(
    clf: ExtraTreesClassifier,
    X_feat: np.ndarray,
    y_true: np.ndarray,
    conf_th: float = CONF_TH,
    margin_th: float = MARGIN_TH,
) -> tuple[int, float, float, int, int]:
    probs = clf.predict_proba(X_feat)
    order = np.argsort(probs, axis=1)
    top1_idx = order[:, -1]
    top1_p = probs[np.arange(len(y_true)), top1_idx]
    top2_p = probs[np.arange(len(y_true)), order[:, -2]]
    preds = clf.classes_[top1_idx]

    accepted = (top1_p >= conf_th) & ((top1_p - top2_p) >= margin_th)
    correct = preds == y_true
    errors_total = int(np.sum(~correct))
    errors_caught = int(np.sum((~correct) & (~accepted)))
    n_acc = int(np.sum(accepted))
    cov = (n_acc / len(y_true)) * 100.0
    sel_acc = (float(np.sum(correct & accepted)) / n_acc * 100.0) if n_acc else 0.0
    return n_acc, cov, sel_acc, errors_caught, errors_total


def compressed_size_mib(artifact: dict) -> float:
    buf = io.BytesIO()
    joblib.dump(artifact, buf, compress=3)
    return buf.tell() / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/benchmark MeiKural V5")
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Experiment name to save to models/signova_et_v5.pkl (compress=3)",
    )
    args = parser.parse_args()

    data = np.load(DATA_FILE, allow_pickle=False)
    X = data["X"]
    y = data["y"]
    splits = data["splits"]
    is_v4 = data["is_v4_base"]
    datasets = data["datasets"]

    print(f"Extracting V4 features for {len(X)} sequences...")
    X_feat = transform_sequences(X)

    isl_val = is_v4 & (splits == "validation")
    isl_test = is_v4 & (splits == "test")
    hosp_val = (y == "hospital") & (splits == "validation")
    hosp_test = (y == "hospital") & (splits == "test")
    boost_mask = isl_test & np.isin(y, BOOST_CLASSES)
    other_include = (datasets == "INCLUDE") & (y != "hospital")

    print(
        f"Eval sets: ISL500 val={int(isl_val.sum())}, test={int(isl_test.sum())}, "
        f"hosp val={int(hosp_val.sum())}, hosp test={int(hosp_test.sum())}, "
        f"other_include={int(other_include.sum())}"
    )

    exps = [
        (
            "exp_a_v4_baseline",
            is_v4 & (splits == "train"),
            {"n_estimators": 500, "min_samples_leaf": 1, "max_features": "sqrt"},
            1.0,
            False,
        ),
        (
            "exp_c0_mf010_shortcut",
            (is_v4 | (y == "hospital")) & (splits == "train"),
            {"n_estimators": 500, "min_samples_leaf": 1, "max_features": 0.1},
            1.0,
            True,
        ),
        (
            "exp_v5_mf010_isl2x_leaf2",
            splits == "train",
            {"n_estimators": 500, "min_samples_leaf": 2, "max_features": 0.1},
            2.0,
            False,
        ),
        (
            "exp_v5_mf010_isl3x_leaf2",
            splits == "train",
            {"n_estimators": 500, "min_samples_leaf": 2, "max_features": 0.1},
            3.0,
            False,
        ),
    ]

    v4_preds = None
    if V4_MODEL.exists():
        v4_art = joblib.load(V4_MODEL)
        v4_preds = v4_art["model"].predict(X_feat[isl_test])

    rows = []
    saved_artifact = None

    print("\n" + "=" * 124)
    header = (
        f"{'Experiment':<26} {'Tr':>3} {'Cls':>3} {'Val%':>6} {'Test%':>6} "
        f"{'F1':>5} {'Boost':>6} {'GateAcc':>8} {'Cov':>6} {'ErrC':>5} "
        f"{'HV':>4} {'HT':>4} {'HFP':>3} {'IncFP':>7} {'MiB':>5}"
    )
    print(header)
    print("-" * 124)

    for name, tr_mask, hp, isl_sw, check_inc in exps:
        sw = None
        if isl_sw != 1.0:
            sw = np.where(datasets[tr_mask] == "ISL500", isl_sw, 1.0).astype(
                np.float64
            )
        clf = ExtraTreesClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            **hp,
        )
        clf.fit(X_feat[tr_mask], y[tr_mask], sample_weight=sw)

        val_pred = clf.predict(X_feat[isl_val])
        test_pred = clf.predict(X_feat[isl_test])
        val_acc = accuracy_score(y[isl_val], val_pred) * 100.0
        test_acc = accuracy_score(y[isl_test], test_pred) * 100.0
        macro_f1 = (
            f1_score(y[isl_test], test_pred, average="macro", zero_division=0) * 100.0
        )

        boost_ok = int(np.sum(clf.predict(X_feat[boost_mask]) == y[boost_mask]))
        boost_tot = int(boost_mask.sum())
        n_acc, cov, sel_acc, err_c, err_tot = gate_stats(
            clf, X_feat[isl_test], y[isl_test]
        )

        has_hosp = "hospital" in set(clf.classes_)
        if has_hosp:
            hv_ok = int(np.sum(clf.predict(X_feat[hosp_val]) == "hospital"))
            ht_ok = int(np.sum(clf.predict(X_feat[hosp_test]) == "hospital"))
            hv = f"{hv_ok}/{int(hosp_val.sum())}"
            ht = f"{ht_ok}/{int(hosp_test.sum())}"
            hfp = int(np.sum(test_pred == "hospital"))
            if check_inc:
                fp_n = int(np.sum(clf.predict(X_feat[other_include]) == "hospital"))
                inc_fp = f"{fp_n}/{int(other_include.sum())}"
            else:
                inc_fp = "in_tr"
        else:
            hv, ht, hfp, inc_fp = "n/a", "n/a", 0, "n/a"

        art = {
            "model": clf,
            "sequence_length": 30,
            "feature_version": "canonical_handshape_v4",
            "classes": clf.classes_,
            "model_version": "v5",
            "experiment": name,
            "train_clips": int(tr_mask.sum()),
            "isl_sample_weight": isl_sw,
        }
        size_mib = compressed_size_mib(art)

        print(
            f"{name:<26} {int(tr_mask.sum()):>3} {len(clf.classes_):>3} "
            f"{val_acc:>6.2f} {test_acc:>6.2f} {macro_f1:>5.1f} "
            f"{boost_ok:>2}/{boost_tot:<3} {sel_acc:>7.1f}% {cov:>5.1f}% "
            f"{err_c:>2}/{err_tot:<2} {hv:>4} {ht:>4} {hfp:>3} "
            f"{inc_fp:>7} {size_mib:>5.2f}"
        )

        if name == "exp_a_v4_baseline" and v4_preds is not None:
            agree = int(np.sum(test_pred == v4_preds))
            print(f"   -> parity vs signova_et_v4.pkl on test: {agree}/{len(v4_preds)}")

        rows.append(
            {
                "experiment": name,
                "train_clips": int(tr_mask.sum()),
                "num_classes": len(clf.classes_),
                "isl_sample_weight": isl_sw,
                "isl_val_acc_pct": round(val_acc, 2),
                "isl_test_acc_pct": round(test_acc, 2),
                "isl_test_macro_f1_pct": round(macro_f1, 2),
                "boost_5_correct": f"{boost_ok}/{boost_tot}",
                "gate_accepted": n_acc,
                "gate_coverage_pct": round(cov, 2),
                "gate_selective_acc_pct": round(sel_acc, 2),
                "gate_errors_caught": f"{err_c}/{err_tot}",
                "hospital_val_clip": hv,
                "hospital_test_clip": ht,
                "hospital_fp_on_isl_test": hfp,
                "include_shortcut_fp": inc_fp,
                "pkl_compress3_mib": round(size_mib, 2),
            }
        )

        if args.save == name:
            saved_artifact = art

    print("=" * 124)

    with open(RESULTS_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved metrics table: {RESULTS_CSV.resolve()}")

    if args.save:
        if saved_artifact is None:
            raise ValueError(f"Unknown --save experiment name: {args.save}")
        if args.save == "exp_c0_mf010_shortcut":
            raise ValueError("Refusing to save shortcut control model c0.")
        OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(saved_artifact, OUT_MODEL, compress=3)
        mb = OUT_MODEL.stat().st_size / (1024 * 1024)
        print(f"Saved V5 model ({args.save}): {OUT_MODEL.resolve()} ({mb:.2f} MiB)")

        # Quick post-save gate sweep on ISL500 val and test
        clf = saved_artifact["model"]
        print("\n=== Post-Save V5 Gate Sweep (ISL500 val=54, test=81) ===")
        for c_th, m_th in [(0.20, 0.10), (0.25, 0.10), (0.25, 0.15), (0.30, 0.15), (0.35, 0.15)]:
            va_n, va_c, va_a, va_ec, va_et = gate_stats(clf, X_feat[isl_val], y[isl_val], c_th, m_th)
            te_n, te_c, te_a, te_ec, te_et = gate_stats(clf, X_feat[isl_test], y[isl_test], c_th, m_th)
            print(
                f"  conf>={c_th:.2f} margin>={m_th:.2f} | "
                f"Val {va_n:2d}/54 ({va_c:4.1f}%) acc={va_a:5.1f}% err={va_ec}/{va_et} | "
                f"Test {te_n:2d}/81 ({te_c:4.1f}%) acc={te_a:5.1f}% err={te_ec}/{te_et}"
            )

        print("\n=== Hospital Val/Test Top-3 Probabilities ===")
        for split_name, mask in (("val", hosp_val), ("test", hosp_test)):
            idxs = np.where(mask)[0]
            probs = clf.predict_proba(X_feat[idxs])
            for k, idx in enumerate(idxs):
                top = np.argsort(probs[k])[::-1][:3]
                top_s = ", ".join(f"{clf.classes_[j]}:{probs[k, j]:.2f}" for j in top)
                print(f"  [{split_name}] {data['video_paths'][idx]} -> {top_s}")
    else:
        print("Dry run complete — pass --save <experiment> to write models/signova_et_v5.pkl.")


if __name__ == "__main__":
    main()
