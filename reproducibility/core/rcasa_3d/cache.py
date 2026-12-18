"""RCASA-3D cache reader — faithful re-implementation of the 3D evidence loader.

Mirrors the original 3D evidence-loading contract so the calibration and
arbitration experiments remain directly comparable.

Evidence model per point:

    dense:
        d_hyp  = d_i
        d_conf = kappa_i

    sparse:
        s_hyp  = argmax concept from sparse COO votes
        s_conf = winning cross-view agreement fraction

The coordinate check is an explicit alignment gate: cache and GT must represent
the same points in the same order.
"""
from __future__ import annotations

import glob
import os
import sys
from typing import List, Optional, Tuple

import numpy as np


SOURCES = ("dense", "sparse")
N_CONCEPTS = 200


# --------------------------------------------------------------------- class space
def load_class_space(
    gfsvl_dir: str,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Return ScanNet200 concept names and the GFSS base/novel index arrays."""
    meta = os.path.join(
        gfsvl_dir,
        "pointcept/datasets/preprocessing/scannet/meta_data",
    )
    if meta not in sys.path:
        sys.path.insert(0, meta)

    import scannet200_constants as C

    names = list(C.CLASS_LABELS_200)
    base = set(C.CLASS_LABELS_BASE)
    novel = set(c for c in C.CLASS_LABELS_BASE_NOVEL if c not in base)

    base_ids = np.array(
        [i for i, n in enumerate(names) if n in base],
        dtype=np.int64,
    )
    novel_ids = np.array(
        [i for i, n in enumerate(names) if n in novel],
        dtype=np.int64,
    )

    return names, base_ids, novel_ids


def synthetic_class_space() -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Self-test class space: 12 base + 45 novel out of 200."""
    names = [f"c{i:03d}" for i in range(N_CONCEPTS)]
    return (
        names,
        np.arange(0, 12, dtype=np.int64),
        np.arange(12, 57, dtype=np.int64),
    )


# ------------------------------------------------------------------ scene loading
def reduce_sparse(
    s_pt,
    s_concept,
    s_val,
    n_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """COO votes -> per-point (maximum agreement, winning concept)."""
    score = np.zeros(n_points, np.float32)
    hyp = np.full(n_points, -1, np.int64)

    if len(s_pt) == 0:
        return score, hyp

    order = np.lexsort((s_val, s_pt))
    p = s_pt[order]
    v = s_val[order]
    c = s_concept[order]

    last = np.ones(len(p), bool)
    last[:-1] = p[1:] != p[:-1]

    pts = p[last].astype(np.int64)
    score[pts] = v[last]
    hyp[pts] = c[last]

    return score, hyp


def sparse_vote_stats(
    s_pt,
    s_val,
    n_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-point sparse vote count and top1-minus-top2 margin."""
    n_votes = np.zeros(n_points, dtype=np.int64)
    margin = np.zeros(n_points, dtype=np.float32)

    if len(s_pt) == 0:
        return n_votes, margin

    pt = np.asarray(s_pt, dtype=np.int64)

    n_votes = np.bincount(
        pt,
        minlength=n_points,
    )[:n_points].astype(np.int64)

    val = np.asarray(s_val, dtype=np.float32)

    order = np.lexsort((val, pt))
    p = pt[order]
    v = val[order]

    is_last = np.ones(len(p), bool)
    is_last[:-1] = p[1:] != p[:-1]

    idx = np.nonzero(is_last)[0]
    pts = p[idx]
    top1 = v[idx]

    prev = idx - 1
    same = (prev >= 0) & (p[np.maximum(prev, 0)] == pts)
    top2 = np.where(
        same,
        v[np.maximum(prev, 0)],
        top1,
    )

    margin[pts] = top1 - top2

    return n_votes, margin


def sparse_gt_hit(
    s_pt,
    s_concept,
    gt: np.ndarray,
    n_points: int,
) -> np.ndarray:
    """Whether the GT concept appears anywhere in each point's sparse vote table."""
    out = np.zeros(n_points, dtype=bool)

    if len(s_pt) == 0:
        return out

    pt = np.asarray(s_pt, dtype=np.int64)

    hit = (
        np.asarray(s_concept, dtype=np.int64)
        == gt[pt]
    )

    if hit.any():
        out[np.unique(pt[hit])] = True

    return out


def find_gt(
    gt_root: str,
    scene: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Locate coord.npy and segment200.npy across ScanNet200 splits."""
    for split in ("val", "train", "test"):
        d = os.path.join(gt_root, split, scene)

        seg = os.path.join(d, "segment200.npy")
        crd = os.path.join(d, "coord.npy")

        if os.path.isfile(seg) and os.path.isfile(crd):
            return crd, seg

    return None, None


def scene_paths(cache_dir: str) -> List[str]:
    """Sorted per-scene NPZ cache paths."""
    return sorted(
        glob.glob(os.path.join(cache_dir, "*.npz"))
    )


def load_scene(
    npz_path: str,
    gt_root: str,
    want_votes: bool = True,
) -> Optional[dict]:
    """Assemble one scene's two-source evidence and GT.

    Returns None when the cache cannot be safely aligned with the GT point cloud.
    """
    z = np.load(npz_path, allow_pickle=True)

    scene = str(z["scene_id"])
    coord = z["coord"].astype(np.float32)
    n_points = coord.shape[0]

    crd, seg = find_gt(gt_root, scene)

    if crd is None:
        return None

    gt_coord = np.load(crd).astype(np.float32)

    if (
        gt_coord.shape != coord.shape
        or not np.allclose(gt_coord, coord, atol=1e-3)
    ):
        return None

    gt = np.load(seg).reshape(-1).astype(np.int64)

    s_pt = z["s_pt"]
    s_concept = z["s_concept"].astype(np.int64)
    s_val = z["s_val"].astype(np.float32)

    s_conf, s_hyp = reduce_sparse(
        s_pt,
        s_concept,
        s_val,
        n_points,
    )

    n_votes, vote_margin = sparse_vote_stats(
        s_pt,
        s_val,
        n_points,
    )

    out = dict(
        scene=scene,
        n_points=n_points,
        gt=gt,
        coord=coord,
        valid=(gt >= 0) & (gt < N_CONCEPTS),

        d_hyp=z["d_i"].astype(np.int64),
        d_conf=z["kappa_i"].astype(np.float32),

        s_hyp=s_hyp,
        s_conf=s_conf,

        seen=z["seen"].astype(np.float32),

        n_votes_pt=n_votes,
        vote_margin=vote_margin,
        n_votes=int(len(s_pt)),
    )

    out["has_s"] = out["s_hyp"] >= 0

    out["sparse_gt_hit"] = (
        sparse_gt_hit(
            s_pt,
            s_concept,
            gt,
            n_points,
        )
        if want_votes
        else np.zeros(n_points, dtype=bool)
    )

    return out
