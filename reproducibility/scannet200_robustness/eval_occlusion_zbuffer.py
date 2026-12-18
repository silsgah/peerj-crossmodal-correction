
#!/usr/bin/env python3

"""
ACCV rebuttal: visibility / occlusion control for ScanNet200.

Uses the frozen 312-scene RegionPLC dense cache and the ORIGINAL saved
SAM3 novel-id PNGs.

Controls:
  dense          : cached RegionPLC
  original       : submitted projection rule (frustum only; no occlusion)
  zbuf_2cm       : geometry z-buffer, epsilon = 0.02 m
  zbuf_5cm       : geometry z-buffer, epsilon = 0.05 m
  zbuf_10cm      : geometry z-buffer, epsilon = 0.10 m

IMPORTANT:
This is z-buffer visibility computed from the ScanNet scene point geometry,
NOT sensor-depth-map visibility.

The original lifting semantics are preserved:
  score(i,c) = votes(i,c) / number_of_views_point_is_seen
and at tau=0.5 the winning novel hypothesis overwrites RegionPLC.
"""

import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image


N_CLASSES = 57
N_BASE = 12

BASE_IDX = list(range(0, N_BASE))
NOVEL_IDX = list(range(N_BASE, N_CLASSES))
NOVEL_IDS = np.arange(N_BASE, N_CLASSES, dtype=np.int64)

EPSILONS = (0.02, 0.05, 0.10)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--frame_stride", type=int, default=1)
    return p.parse_args()


def load_K(path):
    M = np.loadtxt(path).astype(np.float64)
    return M[:3, :3]


def finish_votes(votes, seen, min_views=1):
    """
    Same vote normalisation / winner semantics as frozen ACCV lift_sparse().
    """
    seen_safe = np.maximum(seen.astype(np.float32), 1.0)

    score = votes.astype(np.float32) / seen_safe[:, None]

    best_col = score.argmax(axis=1)
    rows = np.arange(score.shape[0])

    best_score = score[rows, best_col]
    best_eval = NOVEL_IDS[best_col].copy()

    best_eval[
        (best_score <= 0.0) |
        (seen < min_views)
    ] = -1

    return best_score, best_eval


def add_votes(votes, point_idx, labels):
    """
    Vectorised equivalent of the frozen implementation's point loop.

    Saved SAM3 labels contain eval indices:
      0      = none
      12..56 = novel evaluation classes.
    """
    m = (labels >= N_BASE) & (labels < N_CLASSES)

    if not np.any(m):
        return

    pi = point_idx[m]
    ci = labels[m] - N_BASE

    np.add.at(votes, (pi, ci), 1)


def lift_original_and_zbuffer(
    coord,
    scene_frames,
    frame_stride=1,
):
    """
    Compute original lifting and all three visibility-aware variants in one
    projection pass.

    Z-buffer construction:
      - project every front-facing point to its rounded image pixel;
      - determine minimum camera depth z_min at each occupied pixel;
      - point i is visible iff z_i <= z_min(pixel_i) + epsilon.
    """

    N = len(coord)
    P = len(NOVEL_IDS)

    # uint16 is sufficient for the number of ScanNet views and halves memory.
    votes_orig = np.zeros((N, P), dtype=np.uint16)
    seen_orig = np.zeros(N, dtype=np.uint16)

    votes_z = {
        eps: np.zeros((N, P), dtype=np.uint16)
        for eps in EPSILONS
    }

    seen_z = {
        eps: np.zeros(N, dtype=np.uint16)
        for eps in EPSILONS
    }

    hom = np.concatenate(
        [coord.astype(np.float64),
         np.ones((N, 1), dtype=np.float64)],
        axis=1
    ).T

    pose_dir = scene_frames / "pose"
    sam_dir = scene_frames / "sam3_labels"
    intr_path = scene_frames / "intrinsic" / "intrinsic_color.txt"

    if not intr_path.is_file():
        raise RuntimeError(f"missing intrinsic: {intr_path}")

    if not pose_dir.is_dir():
        raise RuntimeError(f"missing pose dir: {pose_dir}")

    if not sam_dir.is_dir():
        raise RuntimeError(f"missing SAM3 labels: {sam_dir}")

    K = load_K(intr_path)

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    pngs = sorted(sam_dir.glob("*.png"))[::frame_stride]

    frame_count = 0
    frustum_obs = 0

    visible_obs = {
        eps: 0
        for eps in EPSILONS
    }

    for png in pngs:

        name = png.stem
        pose_file = pose_dir / f"{name}.txt"

        if not pose_file.is_file():
            continue

        pose = np.loadtxt(pose_file).astype(np.float64)

        if pose.shape != (4, 4):
            continue

        if not np.isfinite(pose).all():
            continue

        lab = np.array(Image.open(png)).astype(np.int64)

        if lab.ndim != 2:
            raise RuntimeError(
                f"{png}: expected HxW label PNG, got {lab.shape}"
            )

        H, W = lab.shape

        # cam->world pose in ScanNet, therefore invert for world->camera.
        cam = (np.linalg.inv(pose) @ hom).T[:, :3]

        z = cam[:, 2]

        # Compute projection while suppressing harmless division warnings for
        # points behind / on the camera plane.
        with np.errstate(divide="ignore", invalid="ignore"):
            uf = fx * cam[:, 0] / z + cx
            vf = fy * cam[:, 1] / z + cy

        # Only valid positive-z projections can ever be used.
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

        frame_count += 1

        # ------------------------------------------------------------
        # ORIGINAL SUBMITTED VISIBILITY:
        # all frustum-valid points count as seen.
        # ------------------------------------------------------------
        seen_orig[idx] += 1
        frustum_obs += int(idx.size)

        e = lab[v, u]
        add_votes(votes_orig, idx, e)

        # ------------------------------------------------------------
        # GEOMETRY Z-BUFFER.
        # Each rounded image pixel retains the nearest projected
        # point-cloud depth.
        # ------------------------------------------------------------
        pix = v * W + u
        zi = z[idx]

        zmin = np.full(H * W, np.inf, dtype=np.float64)

        np.minimum.at(
            zmin,
            pix,
            zi
        )

        nearest = zmin[pix]

        for eps in EPSILONS:

            vis_local = zi <= (nearest + eps)

            if not np.any(vis_local):
                continue

            vidx = idx[vis_local]
            vu = u[vis_local]
            vv = v[vis_local]

            seen_z[eps][vidx] += 1
            visible_obs[eps] += int(vidx.size)

            ve = lab[vv, vu]
            add_votes(
                votes_z[eps],
                vidx,
                ve
            )

    original = finish_votes(
        votes_orig,
        seen_orig
    )

    zbuffer = {
        eps: finish_votes(
            votes_z[eps],
            seen_z[eps]
        )
        for eps in EPSILONS
    }

    diagnostics = dict(
        frames=frame_count,
        frustum_obs=frustum_obs,
        visible_obs=visible_obs,
    )

    return original, zbuffer, diagnostics


def metrics(acc, base_idx, novel_idx):
    b = float(acc.miou(base_idx))
    n = float(acc.miou(novel_idx))
    h = 2.0 * b * n / (b + n) if (b + n) > 0 else 0.0
    return b, n, h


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

    # Use the exact metric implementation used by RegionPLC / frozen ACCV.
    sys.path.insert(
        0,
        str(ROOT / "cgs3d")
    )

    from regionplc_dense_eval import IoU

    files = sorted(CACHE.glob("*.npz"))

    if args.limit > 0:
        files = files[:args.limit]

    print("=" * 88)
    print("ACCV OCCLUSION / Z-BUFFER CONTROL")
    print("=" * 88)

    print("cache       :", CACHE)
    print("frames      :", FRAMES)
    print("scenes      :", len(files))
    print("tau         :", args.tau)
    print("stride      :", args.frame_stride)
    print("epsilons    :", EPSILONS)
    print()

    if not files:
        raise SystemExit("No dense57 cache files found.")

    acc = {
        "dense": IoU(N_CLASSES),
        "original": IoU(N_CLASSES),
        "zbuf_2cm": IoU(N_CLASSES),
        "zbuf_5cm": IoU(N_CLASSES),
        "zbuf_10cm": IoU(N_CLASSES),
    }

    total_frustum_obs = 0

    total_visible_obs = {
        eps: 0
        for eps in EPSILONS
    }

    valid_points = 0

    sparse_points = {
        "original": 0,
        "zbuf_2cm": 0,
        "zbuf_5cm": 0,
        "zbuf_10cm": 0,
    }

    override_points = {
        "original": 0,
        "zbuf_2cm": 0,
        "zbuf_5cm": 0,
        "zbuf_10cm": 0,
    }

    t0 = time.time()

    for j, path in enumerate(files, start=1):

        zc = np.load(path)

        scene = str(zc["scene_id"])
        coord = zc["coord"].astype(np.float32)
        dense = zc["dense"].astype(np.int64)
        gt = zc["gt"].astype(np.int64)
        valid = zc["valid"].astype(bool)

        sf = FRAMES / scene

        if not sf.is_dir():
            raise RuntimeError(
                f"{scene}: frame directory missing: {sf}"
            )

        (orig_score, orig_eval), zbuf, diag = \
            lift_original_and_zbuffer(
                coord,
                sf,
                frame_stride=args.frame_stride,
            )

        # Frozen dense baseline.
        acc["dense"].add(
            dense,
            gt,
            valid
        )

        # ------------------------------------------------------------
        # Original submitted projection / consensus.
        # ------------------------------------------------------------
        pred = dense.copy()

        take = orig_score >= args.tau
        pred[take] = orig_eval[take]

        acc["original"].add(
            pred,
            gt,
            valid
        )

        sparse_points["original"] += int(
            np.count_nonzero(
                (orig_score > 0) & valid
            )
        )

        override_points["original"] += int(
            np.count_nonzero(
                take & valid
            )
        )

        # ------------------------------------------------------------
        # Visibility-aware variants.
        # ------------------------------------------------------------
        for eps, tag in [
            (0.02, "zbuf_2cm"),
            (0.05, "zbuf_5cm"),
            (0.10, "zbuf_10cm"),
        ]:

            score, ev = zbuf[eps]

            pred = dense.copy()
            take = score >= args.tau
            pred[take] = ev[take]

            acc[tag].add(
                pred,
                gt,
                valid
            )

            sparse_points[tag] += int(
                np.count_nonzero(
                    (score > 0) & valid
                )
            )

            override_points[tag] += int(
                np.count_nonzero(
                    take & valid
                )
            )

        valid_points += int(valid.sum())

        total_frustum_obs += diag["frustum_obs"]

        for eps in EPSILONS:
            total_visible_obs[eps] += \
                diag["visible_obs"][eps]

        elapsed = time.time() - t0

        print(
            f"[{j:3d}/{len(files)}] "
            f"{scene}  "
            f"N={len(coord):,}  "
            f"frames={diag['frames']:3d}  "
            f"time={elapsed/60:.1f}m",
            flush=True
        )

    print()
    print("=" * 88)
    print("METRICS @ TAU =", args.tau)
    print("=" * 88)

    results = {}

    for tag in [
        "dense",
        "original",
        "zbuf_2cm",
        "zbuf_5cm",
        "zbuf_10cm",
    ]:

        b, n, h = metrics(
            acc[tag],
            BASE_IDX,
            NOVEL_IDX
        )

        results[tag] = (b, n, h)

        print(
            f"{tag:12s} "
            f"base {b:6.2f} | "
            f"novel {n:6.2f} | "
            f"HM {h:6.2f}"
        )

    print()
    print("=" * 88)
    print("VISIBILITY DIAGNOSTICS")
    print("=" * 88)

    print(
        f"frustum point-view observations : "
        f"{total_frustum_obs:,}"
    )

    for eps in EPSILONS:

        vis = total_visible_obs[eps]

        removed = (
            100.0 *
            (1.0 - vis / max(total_frustum_obs, 1))
        )

        print(
            f"z-buffer eps={eps:0.2f} m : "
            f"visible={vis:,}  "
            f"occluded/removed={removed:6.2f}%"
        )

    print()
    print("Evaluable point coverage:")

    for tag in [
        "original",
        "zbuf_2cm",
        "zbuf_5cm",
        "zbuf_10cm",
    ]:

        sparse_pct = (
            100.0 *
            sparse_points[tag] /
            max(valid_points, 1)
        )

        override_pct = (
            100.0 *
            override_points[tag] /
            max(valid_points, 1)
        )

        print(
            f"{tag:12s} "
            f"any-SAM3={sparse_pct:6.2f}%  "
            f"tau-pass={override_pct:6.2f}%"
        )

    print()
    print("=" * 88)
    print(
        f"runtime min: {(time.time()-t0)/60:.2f}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
