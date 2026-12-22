import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROC_DIR = Path("data/processed")
LANDMARKS_CSV = PROC_DIR / "landmarks_all.csv"
MANIFEST_CSV = PROC_DIR / "training_manifest.csv"
V4_NPZ = PROC_DIR / "signova_sequences_detected.npz"
META_CSV = Path("data/raw/isl_isolated_40words/metadata.csv")
OUT_NPZ = PROC_DIR / "signova_sequences_v5.npz"

SEQ_LEN = 30
COORD_COLS = [
    f"{side}_{axis}{i}"
    for side in ("left", "right")
    for axis in ("x", "y", "z")
    for i in range(21)
]


def norm_path(p: str) -> str:
    return str(p).replace("\\", "/").strip().lower()


def row_to_vec(row: dict[str, str]) -> np.ndarray:
    lp = float(row["left_present"])
    rp = float(row["right_present"])
    coords = [float(row[c]) for c in COORD_COLS]
    return np.array([lp, rp, *coords], dtype=np.float32)


def resample_detected(rows: list[dict[str, str]], target: int = SEQ_LEN) -> np.ndarray:
    det = [r for r in rows if r["left_present"] == "1" or r["right_present"] == "1"]
    if not det:
        raise ValueError("Clip has zero detected hand frames")
    det.sort(key=lambda r: int(r["frame_index"]))
    arr = np.stack([row_to_vec(r) for r in det], axis=0)
    idx = np.round(np.linspace(0, len(arr) - 1, target)).astype(int)
    return arr[idx]


def main() -> None:
    with open(MANIFEST_CSV, "r", encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    target_meta = {norm_path(r["video_path"]): r for r in manifest}
    print(f"Manifest clips: {len(target_meta)}")

    with open(META_CSV, "r", encoding="utf-8-sig", newline="") as f:
        meta_by_path = {norm_path(r["video_path"]): r for r in csv.DictReader(f)}

    v4 = np.load(V4_NPZ, allow_pickle=False)
    v4_paths = [norm_path(p) for p in v4["video_paths"]]
    v4_index = {p: i for i, p in enumerate(v4_paths)}
    v4_classes = {str(c).strip().lower() for c in v4["y"]}
    print(f"Frozen V4 clips: {len(v4_paths)} across {len(v4_classes)} classes")

    # Group landmark frames only for manifest paths
    frames_by_vp: dict[str, list[dict[str, str]]] = defaultdict(list)
    with open(LANDMARKS_CSV, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            vp = norm_path(row["video_path"])
            if vp in target_meta:
                frames_by_vp[vp].append(row)

    missing = sorted(set(target_meta) - set(frames_by_vp))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} manifest clips in landmarks_all.csv")

    seqs: dict[str, np.ndarray] = {}
    for vp in sorted(target_meta):
        seqs[vp] = resample_detected(frames_by_vp[vp], SEQ_LEN)

    # Full parity check against all 405 frozen V4 rows
    worst_diff = 0.0
    for i, vp in enumerate(v4_paths):
        if vp not in seqs:
            raise RuntimeError(f"Frozen V4 clip missing from manifest: {vp}")
        diff = float(np.max(np.abs(v4["X"][i] - seqs[vp])))
        worst_diff = max(worst_diff, diff)
        v4_lbl = str(v4["y"][i]).strip().lower()
        man_lbl = target_meta[vp]["label"].strip().lower()
        if v4_lbl != man_lbl:
            raise RuntimeError(f"Label mismatch on {vp}: v4={v4_lbl} vs manifest={man_lbl}")
    print(f"V4 parity check across {len(v4_paths)} clips: worst_abs_diff = {worst_diff:.8f}")
    if worst_diff > 1e-6:
        raise RuntimeError(f"Parity failed (worst_diff={worst_diff})")

    # Check sha256 leakage between frozen V4 val/test and newly added clips
    v4_eval_sha = {
        meta_by_path[vp]["sha256"].strip().lower()
        for i, vp in enumerate(v4_paths)
        if str(v4["splits"][i]) in {"validation", "test"}
        and vp in meta_by_path
        and meta_by_path[vp]["sha256"].strip()
    }
    added_vps = sorted(set(target_meta) - set(v4_index))
    leaks = [
        vp
        for vp in added_vps
        if vp in meta_by_path
        and meta_by_path[vp]["sha256"].strip().lower() in v4_eval_sha
    ]
    print(f"SHA-256 overlap (added clips vs frozen V4 val/test): {len(leaks)}")
    if leaks:
        raise RuntimeError(f"Duplicate leakage detected: {leaks[:5]}")

    # Deterministic clip-level split for hospital (20 INCLUDE + 1 CISLR -> 15/3/3)
    # NOTE: INCLUDE signer field holds per-clip filenames, so this is NOT signer-independent.
    hosp_vps = sorted(
        vp for vp in added_vps if target_meta[vp]["label"].strip().lower() == "hospital"
    )
    hosp_include = [
        vp for vp in hosp_vps if target_meta[vp]["dataset"].strip().upper() == "INCLUDE"
    ]
    hosp_other = [vp for vp in hosp_vps if vp not in hosp_include]
    rng = random.Random(42)
    rng.shuffle(hosp_include)
    hosp_split: dict[str, str] = {}
    for vp in hosp_other:
        hosp_split[vp] = "train"
    for vp in hosp_include[:3]:
        hosp_split[vp] = "validation"
    for vp in hosp_include[3:6]:
        hosp_split[vp] = "test"
    for vp in hosp_include[6:]:
        hosp_split[vp] = "train"

    xs, ys, splits, paths, datasets, signers, is_v4 = [], [], [], [], [], [], []
    for i, vp in enumerate(v4_paths):
        rec = target_meta[vp]
        xs.append(seqs[vp])
        ys.append(str(v4["y"][i]).strip())
        splits.append(str(v4["splits"][i]).strip())
        paths.append(str(v4["video_paths"][i]))
        datasets.append(rec["dataset"].strip())
        signers.append(rec["signer"].strip())
        is_v4.append(True)

    for vp in added_vps:
        rec = target_meta[vp]
        lbl = rec["label"].strip()
        if lbl.lower() in v4_classes:
            sp = "train"
        elif lbl.lower() == "hospital":
            sp = hosp_split[vp]
        else:
            raise RuntimeError(f"Unexpected non-V4 label in manifest: {lbl}")
        xs.append(seqs[vp])
        ys.append(lbl)
        splits.append(sp)
        paths.append(rec["video_path"].strip())
        datasets.append(rec["dataset"].strip())
        signers.append(rec["signer"].strip())
        is_v4.append(False)

    X_out = np.stack(xs, axis=0).astype(np.float32)
    y_out = np.array(ys)
    splits_out = np.array(splits)
    is_v4_out = np.array(is_v4, dtype=bool)

    np.savez_compressed(
        OUT_NPZ,
        X=X_out,
        y=y_out,
        splits=splits_out,
        video_paths=np.array(paths),
        datasets=np.array(datasets),
        signers=np.array(signers),
        is_v4_base=is_v4_out,
    )

    print(f"\nSaved {OUT_NPZ.resolve()} ({OUT_NPZ.stat().st_size / (1024 * 1024):.2f} MiB)")
    print(f"X={X_out.shape} | classes={len(set(ys))}")
    print("Splits (all):", dict(Counter(splits_out.tolist())))
    print("Splits (hospital):", dict(Counter(splits_out[y_out == "hospital"].tolist())))
    print("Splits (V4 base):", dict(Counter(splits_out[is_v4_out].tolist())))
    print("Added extra V4-class clips -> train:", int(np.sum((~is_v4_out) & (y_out != "hospital"))))


if __name__ == "__main__":
    main()
