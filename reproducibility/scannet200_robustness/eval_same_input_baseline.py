
#!/usr/bin/env python3

"""
ACCV rebuttal: same-input SAM3 control.

All rows use exactly the same:
  - frozen RegionPLC dense predictions
  - saved novel-only SAM3 masks
  - RGB camera poses/intrinsics
  - ScanNet200 312-scene evaluation set

Rows:
  dense          : RegionPLC only
  direct_any     : any SAM3 vote overwrites dense (no consensus filtering)
  consensus_020  : sparse agreement >= 0.20
  consensus_030  : sparse agreement >= 0.30
  consensus_040  : sparse agreement >= 0.40
  submitted_050  : sparse agreement >= 0.50

The purpose is NOT parameter selection.  The thresholds are reported as a
fixed ladder showing how performance changes when cross-view consistency is
introduced.

SAM3 masks are novel-only, so a separate sparse-only diagnostic reports
novel mIoU and coverage, but is not claimed as a complete 57-way method.
"""

import argparse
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

THRESHOLDS = (
    ("direct_any", None),
    ("consensus_020", 0.20),
    ("consensus_030", 0.30),
    ("consensus_040", 0.40),
    ("submitted_050", 0.50),
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def load_K(path):
    M = np.loadtxt(path).astype(np.float64)
    return M[:3, :3]


def lift_sparse(coord, scene_frames):
    """
    Exact original frustum-only projection/voting semantics.
    No z-buffer here: this experiment isolates consensus only.
    """

    N = len(coord)
    P = len(NOVEL_IDS)

    votes = np.zeros((N, P), dtype=np.uint16)
    seen = np.zeros(N, dtype=np.uint16)

    hom = np.concatenate(
        [
            coord.astype(np.float64),
            np.ones((N, 1), dtype=np.float64)
        ],
        axis=1
    ).T

    pose_dir = scene_frames / "pose"
    sam_dir = scene_frames / "sam3_labels"
    intr = scene_frames / "intrinsic" / "intrinsic_color.txt"

    K = load_K(intr)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    frames = 0

    for png in sorted(sam_dir.glob("*.png")):

        pose_file = pose_dir / f"{png.stem}.txt"

        if not pose_file.is_file():
            continue

        pose = np.loadtxt(pose_file).astype(np.float64)

        if pose.shape != (4, 4):
            continue

        if not np.isfinite(pose).all():
            continue

        lab = np.asarray(Image.open(png)).astype(np.int64)
        H, W = lab.shape

        cam = (np.linalg.inv(pose) @ hom).T[:, :3]
        z = cam[:, 2]

        with np.errstate(divide="ignore", invalid="ignore"):
            uf = fx * cam[:, 0] / z + cx
            vf = fy * cam[:, 1] / z + cy

        front = (
            (z > 1e-4)
            & np.isfinite(uf)
            & np.isfinite(vf)
        )

        idx0 = np.where(front)[0]

        if idx0.size == 0:
            continue

        u0 = np.rint(uf[idx0]).astype(np.int64)
        v0 = np.rint(vf[idx0]).astype(np.int64)

        inside = (
            (u0 >= 0) & (u0 < W)
            & (v0 >= 0) & (v0 < H)
        )

        idx = idx0[inside]

        if idx.size == 0:
            continue

        u = u0[inside]
        v = v0[inside]

        seen[idx] += 1

        labels = lab[v, u]

        m = (
            (labels >= N_BASE)
            & (labels < N_CLASSES)
        )

        if np.any(m):
            pi = idx[m]
            ci = labels[m] - N_BASE

            np.add.at(
                votes,
                (pi, ci),
                1
            )

        frames += 1

    seen_safe = np.maximum(
        seen.astype(np.float32),
        1.0
    )

    score = (
        votes.astype(np.float32)
        / seen_safe[:, None]
    )

    best_col = score.argmax(axis=1)
    rows = np.arange(N)

    best_score = score[rows, best_col]

    best_eval = NOVEL_IDS[best_col].copy()

    best_eval[
        (best_score <= 0)
        | (seen < 1)
    ] = -1

    return best_score, best_eval, seen, frames


def hm(b, n):
    return (
        2.0 * b * n / (b + n)
        if b + n > 0 else 0.0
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

    files = sorted(CACHE.glob("*.npz"))

    if args.limit > 0:
        files = files[:args.limit]

    acc = {
        "dense": IoU(N_CLASSES),
    }

    for tag, _ in THRESHOLDS:
        acc[tag] = IoU(N_CLASSES)

    # Diagnostic only: pure sparse predictions.
    sparse_acc = IoU(N_CLASSES)

    valid_total = 0
    sparse_any_total = 0

    take_count = {
        tag: 0
        for tag, _ in THRESHOLDS
    }

    t0 = time.time()

    print("=" * 88)
    print("ACCV SAME-INPUT / DIRECT SAM3 CONTROL")
    print("=" * 88)
    print("scenes:", len(files))
    print()

    for j, f in enumerate(files, 1):

        z = np.load(f)

        scene = str(z["scene_id"])
        coord = z["coord"].astype(np.float32)
        dense = z["dense"].astype(np.int64)
        gt = z["gt"].astype(np.int64)
        valid = z["valid"].astype(bool)

        best_score, best_eval, seen, nframes = \
            lift_sparse(
                coord,
                FRAMES / scene
            )

        acc["dense"].add(
            dense,
            gt,
            valid
        )

        has_sparse = best_eval >= 0

        # Pure sparse diagnostic.
        sparse_pred = best_eval.copy()

        sparse_acc.add(
            sparse_pred,
            gt,
            valid
        )

        sparse_any_total += int(
            np.count_nonzero(
                has_sparse & valid
            )
        )

        valid_total += int(valid.sum())

        for tag, tau in THRESHOLDS:

            pred = dense.copy()

            if tau is None:
                # Parameter-free direct project-and-vote:
                # any valid SAM3 hypothesis overwrites dense.
                take = has_sparse
            else:
                take = (
                    has_sparse
                    & (best_score >= tau)
                )

            pred[take] = best_eval[take]

            acc[tag].add(
                pred,
                gt,
                valid
            )

            take_count[tag] += int(
                np.count_nonzero(
                    take & valid
                )
            )

        print(
            f"[{j:3d}/{len(files)}] "
            f"{scene} "
            f"N={len(coord):,} "
            f"frames={nframes:3d} "
            f"sparse={100*has_sparse.mean():5.1f}% "
            f"time={(time.time()-t0)/60:.1f}m",
            flush=True,
        )

    print()
    print("=" * 88)
    print("FULL 57-CLASS SAME-INPUT RESULTS")
    print("=" * 88)

    order = [
        "dense",
        "direct_any",
        "consensus_020",
        "consensus_030",
        "consensus_040",
        "submitted_050",
    ]

    for tag in order:

        b = float(
            acc[tag].miou(BASE_IDX)
        )

        n = float(
            acc[tag].miou(NOVEL_IDX)
        )

        print(
            f"{tag:15s} "
            f"base {b:6.2f} | "
            f"novel {n:6.2f} | "
            f"HM {hm(b,n):6.2f}"
        )

    print()
    print("=" * 88)
    print("OVERRIDE / COVERAGE")
    print("=" * 88)

    print(
        "SAM3 any-vote coverage:",
        f"{100*sparse_any_total/max(valid_total,1):.2f}%"
    )

    for tag, _ in THRESHOLDS:

        print(
            f"{tag:15s}: "
            f"{100*take_count[tag]/max(valid_total,1):6.2f}% "
            f"of evaluable points overwritten"
        )

    # Since SAM3 masks contain no base hypotheses, this is explicitly
    # diagnostic rather than a full-system comparator.
    sparse_novel = float(
        sparse_acc.miou(NOVEL_IDX)
    )

    print()
    print("=" * 88)
    print("NOVEL-ONLY SAM3 DIAGNOSTIC")
    print("=" * 88)

    print(
        f"sparse-only novel mIoU : "
        f"{sparse_novel:.2f}"
    )

    print(
        "NOTE: base classes were not prompted/generated in the saved "
        "SAM3 masks, therefore sparse-only is NOT a complete 57-way "
        "segmentation baseline."
    )

    print()
    print(
        f"runtime min: "
        f"{(time.time()-t0)/60:.2f}"
    )


if __name__ == "__main__":
    main()
