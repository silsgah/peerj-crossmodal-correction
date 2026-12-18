
#!/usr/bin/env python3

"""
ACCV rebuttal: missing-view robustness on ScanNet200.

Everything is frozen except the number of camera views retained.

Protocol:
  - RegionPLC dense cache: fixed
  - SAM3 masks: fixed
  - original frustum-only projection: fixed
  - consensus threshold tau=0.5: fixed
  - NO retuning under reduced-view conditions

View subsets are deterministic and nested per scene:
  100%, 75%, 50%, 25%.

Frames are ranked using SHA256(scene_id/frame_name), then the first k
are retained. Thus 25% subset ⊂ 50% subset ⊂ 75% subset ⊂ 100%.

This experiment isolates robustness to missing observations.
"""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


N_CLASSES = 57
N_BASE = 12

BASE_IDX = list(range(12))
NOVEL_IDX = list(range(12, 57))
NOVEL_IDS = np.arange(12, 57, dtype=np.int64)

KEEP_FRACS = (
    ("views_100", 1.00),
    ("views_075", 0.75),
    ("views_050", 0.50),
    ("views_025", 0.25),
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def load_K(path):
    M = np.loadtxt(path).astype(np.float64)
    return M[:3, :3]


def stable_rank(scene, frame_name):
    key = f"{scene}/{frame_name}".encode("utf-8")
    return hashlib.sha256(key).digest()


def build_nested_subsets(scene, pngs):
    """
    Return deterministic nested sets of retained frame stems.
    """

    ranked = sorted(
        pngs,
        key=lambda p: stable_rank(scene, p.name)
    )

    n = len(ranked)

    subsets = {}

    for tag, frac in KEEP_FRACS:

        if frac >= 1.0:
            k = n
        else:
            k = max(
                1,
                int(round(frac * n))
            )

        subsets[tag] = {
            p.stem
            for p in ranked[:k]
        }

    return subsets


def finish_votes(votes, seen):
    seen_safe = np.maximum(
        seen.astype(np.float32),
        1.0
    )

    score = (
        votes.astype(np.float32)
        / seen_safe[:, None]
    )

    best_col = score.argmax(axis=1)
    rows = np.arange(score.shape[0])

    best_score = score[
        rows,
        best_col
    ]

    best_eval = NOVEL_IDS[
        best_col
    ].copy()

    best_eval[
        (best_score <= 0.0)
        | (seen < 1)
    ] = -1

    return best_score, best_eval


def add_votes(votes, idx, labels):
    m = (
        (labels >= N_BASE)
        & (labels < N_CLASSES)
    )

    if not np.any(m):
        return

    pi = idx[m]
    ci = labels[m] - N_BASE

    np.add.at(
        votes,
        (pi, ci),
        1
    )


def lift_all_view_conditions(
    scene,
    coord,
    scene_frames,
):
    """
    Project each available frame only once, then update the vote/seen
    accumulators for whichever nested view subsets include that frame.
    """

    N = len(coord)
    P = len(NOVEL_IDS)

    votes = {
        tag: np.zeros(
            (N, P),
            dtype=np.uint16
        )
        for tag, _ in KEEP_FRACS
    }

    seen = {
        tag: np.zeros(
            N,
            dtype=np.uint16
        )
        for tag, _ in KEEP_FRACS
    }

    pose_dir = scene_frames / "pose"
    sam_dir = scene_frames / "sam3_labels"
    intr = (
        scene_frames
        / "intrinsic"
        / "intrinsic_color.txt"
    )

    pngs = sorted(
        sam_dir.glob("*.png")
    )

    if not pngs:
        raise RuntimeError(
            f"{scene}: no SAM3 PNGs"
        )

    subsets = build_nested_subsets(
        scene,
        pngs
    )

    K = load_K(intr)

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    hom = np.concatenate(
        [
            coord.astype(np.float64),
            np.ones(
                (N, 1),
                dtype=np.float64
            )
        ],
        axis=1
    ).T

    valid_frames = {
        tag: 0
        for tag, _ in KEEP_FRACS
    }

    for png in pngs:

        frame = png.stem

        active_tags = [
            tag
            for tag, _ in KEEP_FRACS
            if frame in subsets[tag]
        ]

        if not active_tags:
            continue

        pose_file = (
            pose_dir
            / f"{frame}.txt"
        )

        if not pose_file.is_file():
            continue

        pose = np.loadtxt(
            pose_file
        ).astype(np.float64)

        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
        ):
            continue

        lab = np.asarray(
            Image.open(png)
        ).astype(np.int64)

        if lab.ndim != 2:
            raise RuntimeError(
                f"{png}: bad label shape "
                f"{lab.shape}"
            )

        H, W = lab.shape

        cam = (
            np.linalg.inv(pose)
            @ hom
        ).T[:, :3]

        z = cam[:, 2]

        with np.errstate(
            divide="ignore",
            invalid="ignore"
        ):
            uf = (
                fx * cam[:, 0] / z
                + cx
            )
            vf = (
                fy * cam[:, 1] / z
                + cy
            )

        front = (
            (z > 1e-4)
            & np.isfinite(uf)
            & np.isfinite(vf)
        )

        idx0 = np.where(
            front
        )[0]

        if idx0.size == 0:
            continue

        u0 = np.rint(
            uf[idx0]
        ).astype(np.int64)

        v0 = np.rint(
            vf[idx0]
        ).astype(np.int64)

        inside = (
            (u0 >= 0)
            & (u0 < W)
            & (v0 >= 0)
            & (v0 < H)
        )

        idx = idx0[inside]

        if idx.size == 0:
            continue

        u = u0[inside]
        v = v0[inside]

        labels = lab[v, u]

        for tag in active_tags:

            seen[tag][idx] += 1

            add_votes(
                votes[tag],
                idx,
                labels
            )

            valid_frames[tag] += 1

    results = {}

    for tag, _ in KEEP_FRACS:

        results[tag] = finish_votes(
            votes[tag],
            seen[tag]
        )

    requested_frames = {
        tag: len(subsets[tag])
        for tag, _ in KEEP_FRACS
    }

    return (
        results,
        requested_frames,
        valid_frames,
    )


def hm(base, novel):
    return (
        2.0 * base * novel
        / (base + novel)
        if (base + novel) > 0
        else 0.0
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

    sys.path.insert(
        0,
        str(ROOT / "cgs3d")
    )

    from regionplc_dense_eval import IoU

    files = sorted(
        CACHE.glob("*.npz")
    )

    if args.limit > 0:
        files = files[:args.limit]

    acc_dense = IoU(N_CLASSES)

    acc = {
        tag: IoU(N_CLASSES)
        for tag, _ in KEEP_FRACS
    }

    valid_total = 0

    sparse_coverage = {
        tag: 0
        for tag, _ in KEEP_FRACS
    }

    override_count = {
        tag: 0
        for tag, _ in KEEP_FRACS
    }

    requested_total = {
        tag: 0
        for tag, _ in KEEP_FRACS
    }

    valid_frame_total = {
        tag: 0
        for tag, _ in KEEP_FRACS
    }

    t0 = time.time()

    print("=" * 88)
    print("ACCV MISSING-VIEW ROBUSTNESS")
    print("=" * 88)

    print("scenes :", len(files))
    print("tau    :", args.tau)
    print(
        "keep   :",
        [f for _, f in KEEP_FRACS]
    )
    print(
        "subset : deterministic nested "
        "SHA256 frame ranking"
    )
    print()

    for j, f in enumerate(
        files,
        start=1
    ):

        z = np.load(f)

        scene = str(z["scene_id"])

        coord = z[
            "coord"
        ].astype(np.float32)

        dense = z[
            "dense"
        ].astype(np.int64)

        gt = z[
            "gt"
        ].astype(np.int64)

        valid = z[
            "valid"
        ].astype(bool)

        (
            lifted,
            requested,
            valid_frames,
        ) = lift_all_view_conditions(
            scene,
            coord,
            FRAMES / scene,
        )

        acc_dense.add(
            dense,
            gt,
            valid
        )

        valid_total += int(
            valid.sum()
        )

        for tag, _ in KEEP_FRACS:

            best_score, best_eval = (
                lifted[tag]
            )

            has_sparse = (
                best_eval >= 0
            )

            take = (
                has_sparse
                & (best_score >= args.tau)
            )

            pred = dense.copy()

            pred[take] = (
                best_eval[take]
            )

            acc[tag].add(
                pred,
                gt,
                valid
            )

            sparse_coverage[tag] += int(
                np.count_nonzero(
                    has_sparse & valid
                )
            )

            override_count[tag] += int(
                np.count_nonzero(
                    take & valid
                )
            )

            requested_total[tag] += (
                requested[tag]
            )

            valid_frame_total[tag] += (
                valid_frames[tag]
            )

        print(
            f"[{j:3d}/{len(files)}] "
            f"{scene} "
            f"N={len(coord):,} "
            f"views="
            f"{requested['views_100']}/"
            f"{requested['views_075']}/"
            f"{requested['views_050']}/"
            f"{requested['views_025']} "
            f"time="
            f"{(time.time()-t0)/60:.1f}m",
            flush=True
        )

    print()
    print("=" * 88)
    print(
        f"RESULTS @ FIXED TAU={args.tau}"
    )
    print("=" * 88)

    dense_b = float(
        acc_dense.miou(BASE_IDX)
    )

    dense_n = float(
        acc_dense.miou(NOVEL_IDX)
    )

    dense_h = hm(
        dense_b,
        dense_n
    )

    print(
        f"{'dense':12s} "
        f"base {dense_b:6.2f} | "
        f"novel {dense_n:6.2f} | "
        f"HM {dense_h:6.2f}"
    )

    results = {}

    for tag, frac in KEEP_FRACS:

        b = float(
            acc[tag].miou(
                BASE_IDX
            )
        )

        n = float(
            acc[tag].miou(
                NOVEL_IDX
            )
        )

        h = hm(b, n)

        results[tag] = (
            b,
            n,
            h
        )

        print(
            f"{tag:12s} "
            f"base {b:6.2f} | "
            f"novel {n:6.2f} | "
            f"HM {h:6.2f} | "
            f"delta-full "
            f"{h - results.get('views_100',(0,0,h))[2]:+6.2f}"
        )

    print()
    print("=" * 88)
    print("COVERAGE")
    print("=" * 88)

    full_h = results[
        "views_100"
    ][2]

    for tag, frac in KEEP_FRACS:

        cov = (
            100.0
            * sparse_coverage[tag]
            / max(valid_total, 1)
        )

        over = (
            100.0
            * override_count[tag]
            / max(valid_total, 1)
        )

        b, n, h = results[tag]

        print(
            f"{tag:12s} "
            f"keep={100*frac:5.1f}% | "
            f"any-SAM3={cov:6.2f}% | "
            f"tau-pass={over:6.2f}% | "
            f"dHM={h-full_h:+6.2f}"
        )

    print()
    print("=" * 88)
    print("FRAME COUNTS")
    print("=" * 88)

    for tag, frac in KEEP_FRACS:
        print(
            f"{tag:12s} "
            f"requested={requested_total[tag]:,} "
            f"usable={valid_frame_total[tag]:,}"
        )

    print()
    print(
        f"runtime min: "
        f"{(time.time()-t0)/60:.2f}"
    )

    print("=" * 88)


if __name__ == "__main__":
    main()
