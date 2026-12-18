
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


N_CLASSES = 57
BASE = np.arange(12)
NOVEL = np.arange(12, 57)

METHODS = [
    "dense",
    "direct_any",
    "consensus_020",
    "consensus_030",
    "consensus_040",
    "submitted_050",
]

EXPECTED = {
    "dense":         (46.93, 23.78, 31.56),
    "direct_any":    (41.02, 21.31, 28.04),
    "consensus_020": (44.39, 24.51, 31.58),
    "consensus_030": (45.67, 25.86, 33.02),
    "consensus_040": (46.19, 26.35, 33.56),
    "submitted_050": (46.44, 26.42, 33.68),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260827)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def hm(b, n):
    return 2.0 * b * n / (b + n) if (b + n) > 0 else 0.0


def metrics(tp, gt_n, pred_n):
    denom = gt_n + pred_n - tp

    iou = np.divide(
        tp,
        denom,
        out=np.full_like(tp, np.nan, dtype=np.float64),
        where=denom > 0,
    )

    b = float(np.nanmean(iou[BASE]) * 100.0)
    n = float(np.nanmean(iou[NOVEL]) * 100.0)

    return b, n, hm(b, n)


def scene_stats(gt, pred, valid):
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)

    gt_n = np.bincount(
        g,
        minlength=N_CLASSES
    ).astype(np.int64)

    pred_n = np.bincount(
        p,
        minlength=N_CLASSES
    ).astype(np.int64)

    same = g == p

    tp = np.bincount(
        g[same],
        minlength=N_CLASSES
    ).astype(np.int64)

    return tp, gt_n, pred_n


def find_intrinsic(scene_dir):
    candidates = [
        scene_dir / "intrinsic" / "intrinsic_color.txt",
        scene_dir / "intrinsic_color.txt",
    ]

    for p in candidates:
        if p.is_file():
            K = np.loadtxt(p).astype(np.float64)
            return K[:3, :3]

    raise FileNotFoundError(
        f"color intrinsic not found under {scene_dir}"
    )


def find_pose(scene_dir, stem):
    pose_dir = scene_dir / "pose"

    candidates = [
        pose_dir / f"{stem}.txt",
    ]

    # tolerate frame_000123 / frame-000123 naming
    digits = "".join(c for c in stem if c.isdigit())

    if digits:
        candidates.extend([
            pose_dir / f"{digits}.txt",
            pose_dir / f"{int(digits)}.txt",
        ])

    for p in candidates:
        if p.is_file():
            return p

    raise FileNotFoundError(
        f"pose not found for frame {stem} in {pose_dir}"
    )


def get_label_dir(scene_dir):
    p = scene_dir / "sam3_labels"

    if p.is_dir():
        return p

    cands = list(scene_dir.rglob("sam3_labels"))

    if len(cands) == 1:
        return cands[0]

    raise FileNotFoundError(
        f"SAM3 label directory not uniquely found: {scene_dir}"
    )


def lift_original(coord, scene_dir):
    """
    Exact original ScanNet200 semantics:
      - camera frustum only
      - NO depth / z-buffer visibility
      - round projected pixel
      - seen increments for every valid projection
      - SAM3 novel-only labels vote when label in [12,56]
      - score = best_vote / seen
    """

    K = find_intrinsic(scene_dir)
    label_dir = get_label_dir(scene_dir)

    labels = sorted(label_dir.glob("*.png"))

    if not labels:
        raise RuntimeError(
            f"no SAM3 labels for {scene_dir.name}"
        )

    N = len(coord)

    seen = np.zeros(N, dtype=np.uint16)

    # 45 novel classes: eval IDs 12 ... 56
    votes = np.zeros(
        (N, 45),
        dtype=np.uint16,
    )

    used_frames = 0

    for lab_path in labels:

        pose_path = find_pose(
            scene_dir,
            lab_path.stem,
        )

        cam_to_world = np.loadtxt(
            pose_path
        ).astype(np.float64)

        if cam_to_world.shape != (4, 4):
            continue

        if not np.isfinite(cam_to_world).all():
            continue

        try:
            world_to_cam = np.linalg.inv(
                cam_to_world
            )
        except np.linalg.LinAlgError:
            continue

        # world points -> camera
        xyz_cam = (
            coord @ world_to_cam[:3, :3].T
            + world_to_cam[:3, 3]
        )

        z = xyz_cam[:, 2]

        good_z = z > 1e-4

        if not np.any(good_z):
            continue

        lab = np.asarray(
            Image.open(lab_path)
        )

        if lab.ndim != 2:
            lab = lab[..., 0]

        H, W = lab.shape

        proj = xyz_cam @ K.T

        u = np.zeros(N, dtype=np.int64)
        v = np.zeros(N, dtype=np.int64)

        idxz = np.flatnonzero(good_z)

        u[idxz] = np.rint(
            proj[idxz, 0] / z[idxz]
        ).astype(np.int64)

        v[idxz] = np.rint(
            proj[idxz, 1] / z[idxz]
        ).astype(np.int64)

        valid = (
            good_z
            & (u >= 0)
            & (u < W)
            & (v >= 0)
            & (v < H)
        )

        ids = np.flatnonzero(valid)

        if ids.size == 0:
            continue

        seen[ids] += 1

        pix = lab[
            v[ids],
            u[ids]
        ].astype(np.int64)

        vote_mask = (
            (pix >= 12)
            & (pix < 57)
        )

        if np.any(vote_mask):
            pids = ids[vote_mask]
            cls = pix[vote_mask] - 12

            np.add.at(
                votes,
                (pids, cls),
                1,
            )

        used_frames += 1

    best_local = votes.argmax(axis=1)
    best_vote = votes[
        np.arange(N),
        best_local
    ]

    best_eval = (
        best_local + 12
    ).astype(np.int64)

    no_vote = best_vote == 0

    best_eval[no_vote] = -1

    score = np.zeros(
        N,
        dtype=np.float32,
    )

    ok = (
        (seen > 0)
        & (best_vote > 0)
    )

    score[ok] = (
        best_vote[ok].astype(np.float32)
        / seen[ok].astype(np.float32)
    )

    return best_eval, score, used_frames


def pred_for_method(
    dense,
    best_eval,
    score,
    method,
):
    pred = dense.copy()

    has = best_eval >= 0

    if method == "dense":
        return pred

    if method == "direct_any":
        take = has

    elif method == "consensus_020":
        take = has & (score >= 0.20)

    elif method == "consensus_030":
        take = has & (score >= 0.30)

    elif method == "consensus_040":
        take = has & (score >= 0.40)

    elif method == "submitted_050":
        take = has & (score >= 0.50)

    else:
        raise ValueError(method)

    pred[take] = best_eval[take]

    return pred


def percentile(x):
    return (
        float(np.percentile(x, 2.5)),
        float(np.percentile(x, 97.5)),
    )


def main():

    args = parse_args()

    ROOT = Path(args.root)

    CACHE = (
        ROOT
        / "rcasa"
        / "experiments"
        / "accv_rebuttal"
        / "dense57"
    )

    FRAMES = (
        ROOT
        / "cgs3d"
        / "data"
        / "scannet"
        / "frames2d"
    )

    files = sorted(
        CACHE.glob("scene*.npz")
    )

    if args.limit > 0:
        files = files[:args.limit]

    print("=" * 92)
    print("ACCV SAME-INPUT PAIRED SCENE BOOTSTRAP")
    print("=" * 92)
    print("scenes    :", len(files))
    print("bootstrap :", args.bootstrap)
    print("seed      :", args.seed)
    print("unit      : scene")
    print("visibility: original frustum-only, no z-buffer")
    print()

    # shape:
    # method -> [scene, class]
    TP = {
        m: [] for m in METHODS
    }

    GTN = {
        m: [] for m in METHODS
    }

    PREDN = {
        m: [] for m in METHODS
    }

    for i, p in enumerate(files, 1):

        with np.load(
            p,
            allow_pickle=True,
        ) as z:

            scene = str(z["scene_id"])

            dense = z[
                "dense"
            ].astype(np.int64)

            gt = z[
                "gt"
            ].astype(np.int64)

            valid = z[
                "valid"
            ].astype(bool)

            coord = z[
                "coord"
            ].astype(np.float64)

        scene_dir = FRAMES / scene

        best_eval, score, nframes = (
            lift_original(
                coord,
                scene_dir,
            )
        )

        for m in METHODS:

            pred = pred_for_method(
                dense,
                best_eval,
                score,
                m,
            )

            tp, gn, pn = scene_stats(
                gt,
                pred,
                valid,
            )

            TP[m].append(tp)
            GTN[m].append(gn)
            PREDN[m].append(pn)

        if (
            i == 1
            or i % 10 == 0
            or i == len(files)
        ):
            print(
                f"[{i:3d}/{len(files)}] "
                f"{scene} "
                f"frames={nframes} "
                f"any={(best_eval>=0).mean()*100:.2f}%"
            )

    for m in METHODS:
        TP[m] = np.stack(
            TP[m],
            axis=0,
        )

        GTN[m] = np.stack(
            GTN[m],
            axis=0,
        )

        PREDN[m] = np.stack(
            PREDN[m],
            axis=0,
        )

    print()
    print("=" * 92)
    print("IDENTITY GATE")
    print("=" * 92)

    point = {}

    for m in METHODS:

        b, n, h = metrics(
            TP[m].sum(axis=0),
            GTN[m].sum(axis=0),
            PREDN[m].sum(axis=0),
        )

        point[m] = (b, n, h)

        print(
            f"{m:16s} "
            f"base {b:6.2f} | "
            f"novel {n:6.2f} | "
            f"HM {h:6.2f}"
        )

    # For full 312 only, enforce reproduction.
    if len(files) == 312:

        for m, exp in EXPECTED.items():

            got = point[m]

            if any(
                abs(a - b) > 0.035
                for a, b in zip(
                    got,
                    exp,
                )
            ):
                raise RuntimeError(
                    f"identity mismatch for {m}: "
                    f"got={got}, expected={exp}"
                )

        print()
        print("SAME-INPUT IDENTITY: PASS")

    # --------------------------------------------------------
    # Paired non-parametric cluster bootstrap by scene.
    # Same resampled scene multiplicities for every method.
    # --------------------------------------------------------
    S = len(files)
    B = args.bootstrap

    rng = np.random.default_rng(
        args.seed
    )

    weights = rng.multinomial(
        S,
        np.full(
            S,
            1.0 / S,
            dtype=np.float64,
        ),
        size=B,
    ).astype(np.float64)

    boot = {}

    for m in METHODS:

        tp = weights @ TP[m]
        gn = weights @ GTN[m]
        pn = weights @ PREDN[m]

        denom = gn + pn - tp

        iou = np.divide(
            tp,
            denom,
            out=np.full(
                tp.shape,
                np.nan,
                dtype=np.float64,
            ),
            where=denom > 0,
        )

        base = (
            np.nanmean(
                iou[:, BASE],
                axis=1,
            )
            * 100.0
        )

        novel = (
            np.nanmean(
                iou[:, NOVEL],
                axis=1,
            )
            * 100.0
        )

        harmonic = np.divide(
            2.0 * base * novel,
            base + novel,
            out=np.zeros_like(base),
            where=(base + novel) > 0,
        )

        boot[m] = {
            "base": base,
            "novel": novel,
            "hm": harmonic,
        }

    print()
    print("=" * 92)
    print("95% PAIRED SCENE-BOOTSTRAP CI")
    print("=" * 92)

    for m in METHODS:

        bci = percentile(
            boot[m]["base"]
        )

        nci = percentile(
            boot[m]["novel"]
        )

        hci = percentile(
            boot[m]["hm"]
        )

        b, n, h = point[m]

        print(
            f"{m:16s} | "
            f"base {b:5.2f} "
            f"[{bci[0]:5.2f},{bci[1]:5.2f}] | "
            f"novel {n:5.2f} "
            f"[{nci[0]:5.2f},{nci[1]:5.2f}] | "
            f"HM {h:5.2f} "
            f"[{hci[0]:5.2f},{hci[1]:5.2f}]"
        )

    print()
    print("=" * 92)
    print("PAIRED ΔHM: SUBMITTED τ=.50 MINUS CONTROL")
    print("=" * 92)

    submitted = boot[
        "submitted_050"
    ]["hm"]

    for m in [
        "dense",
        "direct_any",
        "consensus_020",
        "consensus_030",
        "consensus_040",
    ]:

        delta = (
            submitted
            - boot[m]["hm"]
        )

        ci = percentile(delta)

        dpoint = (
            point["submitted_050"][2]
            - point[m][2]
        )

        p_le_zero = float(
            np.mean(delta <= 0.0)
        )

        print(
            f"vs {m:14s}: "
            f"ΔHM {dpoint:+6.2f} | "
            f"95% CI "
            f"[{ci[0]:+6.2f},{ci[1]:+6.2f}] | "
            f"P_boot(Δ<=0)={p_le_zero:.4f}"
        )

    print()
    print("=" * 92)
    print("PRIMARY LOAD-BEARING COMPARISON")
    print("=" * 92)

    delta = (
        boot["submitted_050"]["hm"]
        - boot["direct_any"]["hm"]
    )

    ci = percentile(delta)

    print(
        "submitted tau=.50 - direct-any:"
    )

    print(
        f"point ΔHM = "
        f"{point['submitted_050'][2] - point['direct_any'][2]:+.2f}"
    )

    print(
        f"95% paired scene-bootstrap CI = "
        f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
    )

    print()
    print("BOOTSTRAP COMPLETE")


if __name__ == "__main__":
    main()
