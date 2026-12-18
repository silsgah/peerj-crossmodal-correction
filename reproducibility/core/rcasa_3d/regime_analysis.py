"""Minimal RCASA-3D evaluation primitives required by restored evaluators."""
from __future__ import annotations
import numpy as np

N_CONCEPTS = 200


def scene_iu(pred, gt, valid, n_classes=N_CONCEPTS):
    pred = np.asarray(pred, dtype=np.int64)
    gt = np.asarray(gt, dtype=np.int64)
    m = np.asarray(valid, dtype=bool)
    p, y = pred[m], gt[m]
    okp = (p >= 0) & (p < n_classes)
    oky = (y >= 0) & (y < n_classes)
    both = okp & oky
    inter = np.bincount(y[both & (p == y)], minlength=n_classes).astype(np.int64)
    gt_count = np.bincount(y[oky], minlength=n_classes).astype(np.int64)
    pred_count = np.bincount(p[okp], minlength=n_classes).astype(np.int64)
    union = gt_count + pred_count - inter
    return inter, union


def _mean_iou(i, u, ids):
    ids = np.asarray(ids, dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < len(i))]
    if ids.size == 0:
        return float("nan")
    good = u[ids] > 0
    if not np.any(good):
        return float("nan")
    return float(np.mean(i[ids][good] / u[ids][good]))


def metrics_from_iu(inter, union, base_ids, novel_ids):
    i = np.asarray(inter, dtype=np.float64)
    u = np.asarray(union, dtype=np.float64)
    b = _mean_iou(i, u, base_ids)
    n = _mean_iou(i, u, novel_ids)
    hm = (2*b*n/(b+n)) if np.isfinite(b+n) and (b+n) > 0 else float("nan")
    return dict(base_mIoU=b, novel_mIoU=n, HM=float(hm))


def predict(rule, sc, cal):
    d = np.asarray(sc["d_hyp"]).copy()
    if rule == "dense_only":
        return d
    has = np.asarray(sc["has_s"], dtype=bool)
    sh = np.asarray(sc["s_hyp"])
    if rule in ("fixed_weighted", "raw_argmax"):
        take = has & (np.asarray(sc["s_conf"]) > np.asarray(sc["d_conf"]))
        d[take] = sh[take]
        return d
    if rule in ("rcasa", "cal_select", "cal_published"):
        pd = np.asarray(cal["dense"](sc["d_conf"]))
        ps = np.asarray(cal["sparse"](sc["s_conf"]))
        take = has & (np.nan_to_num(ps, nan=0.0) > np.nan_to_num(pd, nan=0.0))
        d[take] = sh[take]
        return d
    raise ValueError(rule)


def predict_oracle(rule, sc):
    if rule != "oracle_source":
        raise ValueError(rule)
    out = np.asarray(sc["d_hyp"]).copy()
    gt = np.asarray(sc["gt"])
    has = np.asarray(sc["has_s"], dtype=bool)
    sparse = np.asarray(sc["s_hyp"])
    dense_ok = out == gt
    sparse_ok = sparse == gt
    take = has & sparse_ok & ~dense_ok
    out[take] = sparse[take]
    return out
