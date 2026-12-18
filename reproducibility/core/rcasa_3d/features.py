"""RCASA-3D contextual features for r_s(x) — cache-only, no new inference.

Feature order is the historical 12-dimensional RCASA-3D feature contract.
"""
from __future__ import annotations
import numpy as np
from rcasa_core.contextual import uncertainty

SOURCES = ("dense", "sparse")

FEATURE_NAMES = (
    "p_self", "p_other", "delta", "abs_delta",
    "unc_self", "unc_other", "other_avail", "agree",
    "seen", "log_n_votes", "vote_margin", "z_rel",
)


def source_correct(sc):
    gt = np.asarray(sc["gt"])
    return {
        "dense": np.asarray(sc["d_hyp"]) == gt,
        "sparse": np.asarray(sc["s_hyp"]) == gt,
    }


def fit_mask(sc, source):
    valid = np.asarray(sc["valid"], dtype=bool)
    if source == "dense":
        return valid
    if source == "sparse":
        return valid & np.asarray(sc["has_s"], dtype=bool)
    raise KeyError(source)


def calibrated_probs(sc, cal):
    d = np.asarray(cal["dense"](np.asarray(sc["d_conf"])), dtype=np.float64)
    s = np.asarray(cal["sparse"](np.asarray(sc["s_conf"])), dtype=np.float64)
    has = np.asarray(sc["has_s"], dtype=bool)
    s = s.copy()
    s[~has] = np.nan
    return {"dense": d, "sparse": s}


def _relative_height(coord):
    z = np.asarray(coord, dtype=np.float64)[:, 2]
    if z.size == 0:
        return z
    lo, hi = float(np.nanmin(z)), float(np.nanmax(z))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-12:
        return np.zeros_like(z)
    return (z - lo) / (hi - lo)


def scene_features(sc, cal):
    p = calibrated_probs(sc, cal)
    has_s = np.asarray(sc["has_s"], dtype=bool)
    agree = has_s & (np.asarray(sc["d_hyp"]) == np.asarray(sc["s_hyp"]))
    seen = np.asarray(sc["seen"], dtype=np.float64)
    n_votes = np.asarray(sc["n_votes_pt"], dtype=np.float64)
    margin = np.asarray(sc["vote_margin"], dtype=np.float64)
    z_rel = _relative_height(sc["coord"])

    feats = {}
    for s, other in (("dense", "sparse"), ("sparse", "dense")):
        ps = np.nan_to_num(p[s], nan=0.0)
        po = np.nan_to_num(p[other], nan=0.0)
        other_avail = has_s.astype(np.float64) if other == "sparse" else np.ones_like(ps)
        delta = ps - po
        feats[s] = np.column_stack([
            ps,
            po,
            delta,
            np.abs(delta),
            uncertainty(ps),
            uncertainty(po),
            other_avail,
            agree.astype(np.float64),
            seen,
            np.log1p(np.maximum(n_votes, 0.0)),
            margin,
            z_rel,
        ]).astype(np.float64, copy=False)
    return feats, p
