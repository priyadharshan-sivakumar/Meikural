import numpy as np


def canonicalize_dominant_hand(X):
    """
    Aligns sequences of shape (N, 30, 128) so the primary active hand is always
    in slot 1 (indices 2:65) and the secondary hand is in slot 2 (indices 65:128),
    mirroring X coordinates when swapping.
    """
    X_canon = X.copy()
    for i in range(len(X_canon)):
        l_count = np.sum(X_canon[i, :, 0] > 0.5)
        r_count = np.sum(X_canon[i, :, 1] > 0.5)

        if r_count > l_count:
            l_pres = X_canon[i, :, 0].copy()
            r_pres = X_canon[i, :, 1].copy()
            l_coords = X_canon[i, :, 2:65].copy()
            r_coords = X_canon[i, :, 65:128].copy()

            l_mask = l_pres > 0.5
            r_mask = r_pres > 0.5
            l_coords[l_mask, 0:21] = 1.0 - l_coords[l_mask, 0:21]
            r_coords[r_mask, 0:21] = 1.0 - r_coords[r_mask, 0:21]

            X_canon[i, :, 0] = r_pres
            X_canon[i, :, 1] = l_pres
            X_canon[i, :, 2:65] = r_coords
            X_canon[i, :, 65:128] = l_coords

    return X_canon


def engineer_features(X):
    """
    Combines wrist-centered trajectories and vertical Y height with explicit
    3D hand-shape geometry (fingertip extensions, thumb pinch distances,
    finger spread, and curl ratios) + peak trajectory bounds.
    """
    N, T, _ = X.shape
    left_present = X[:, :, 0:1]
    right_present = X[:, :, 1:2]

    left_raw = X[:, :, 2:65].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)
    right_raw = X[:, :, 65:128].reshape(N, T, 3, 21).transpose(0, 1, 3, 2)

    def normalize_hand(hand, present):
        mask = present > 0.5
        wrist = hand[:, :, 0:1, :]
        palm_vec = hand[:, :, 9:10, :] - wrist
        scale = np.linalg.norm(palm_vec, axis=-1, keepdims=True)
        scale = np.where(scale < 1e-4, 1.0, scale)

        rel = ((hand - wrist) / scale) * mask[:, :, :, None]
        shape_flat = rel[:, :, 1:, :].reshape(N, T, 60)

        # Explicit 3D finger geometry (16 scale-invariant features per hand)
        tip_ext = np.linalg.norm(rel[:, :, [4, 8, 12, 16, 20], :], axis=-1)
        pinch = np.linalg.norm(
            rel[:, :, [8, 12, 16, 20], :] - rel[:, :, 4:5, :], axis=-1
        )
        spread = np.linalg.norm(
            rel[:, :, [8, 12, 16], :] - rel[:, :, [12, 16, 20], :], axis=-1
        )
        curl = np.linalg.norm(
            rel[:, :, [8, 12, 16, 20], :] - rel[:, :, [5, 9, 13, 17], :], axis=-1
        )
        geom_feats = np.concatenate([tip_ext, pinch, spread, curl], axis=-1) * mask

        wrist_pos = hand[:, :, 0, :] * mask
        count = np.maximum(np.sum(mask, axis=1, keepdims=True), 1.0)
        mean_pos = np.sum(wrist_pos, axis=1, keepdims=True) / count
        rel_traj = (wrist_pos - mean_pos) * mask
        abs_y = wrist_pos[:, :, 1:2]

        wrist_feats = np.concatenate([rel_traj, abs_y], axis=-1)
        return shape_flat, geom_feats, wrist_feats, wrist_pos

    l_shape, l_geom, l_wrist_f, l_raw_w = normalize_hand(left_raw, left_present)
    r_shape, r_geom, r_wrist_f, r_raw_w = normalize_hand(right_raw, right_present)

    both_present = (left_present > 0.5) & (right_present > 0.5)
    inter_hand = (r_raw_w - l_raw_w) * both_present

    frame_feats = np.concatenate(
        [
            left_present, right_present,
            l_shape, r_shape,
            l_geom, r_geom,
            l_wrist_f, r_wrist_f,
            inter_hand,
        ],
        axis=-1,
    )

    velocity = np.diff(frame_feats, axis=1, prepend=frame_feats[:, :1, :])

    mean_f = np.mean(frame_feats, axis=1)
    std_f = np.std(frame_feats, axis=1)
    min_f = np.min(frame_feats, axis=1)
    max_f = np.max(frame_feats, axis=1)
    delta_f = frame_feats[:, -1, :] - frame_feats[:, 0, :]
    vel_mean = np.mean(np.abs(velocity), axis=1)

    idx_15 = np.linspace(0, T - 1, 15).round().astype(int)
    seq_flat = np.concatenate(
        [frame_feats[:, idx_15, :], velocity[:, idx_15, :]], axis=-1
    ).reshape(N, -1)

    combined = np.concatenate(
        [seq_flat, mean_f, std_f, min_f, max_f, delta_f, vel_mean], axis=-1
    )
    return np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)


def transform_sequences(X):
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    X_canon = canonicalize_dominant_hand(arr)
    return engineer_features(X_canon)