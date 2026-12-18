"""RCASA-3D probability-distribution fusion evaluator.

Separate from contextual_eval.py: the validated source-selection evaluator stays frozen.

Fusion ladder:
  prob_avg       fixed 0.5/0.5 mixture (dense fallback if no sparse evidence)
  prob_cal       calibrated correctness weights p_hat_s
  prob_global    global reliability w_s * p_hat_s
  prob_ctx       contextual reliability r_s(x) * p_hat_s

SAM3 evidence is normalized per point:
  P_s(c|i) = s_i(c) / sum_j s_i(j)
where s_i(c) is the cached cross-view agreement fraction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from rcasa_core.calibration import HistogramCalibrator, PlattCalibrator
from rcasa_core.contextual import ContextualReliability, local_informedness
from rcasa_core.reliability import auroc, informedness
from rcasa_2d.evaluate_rcasa import paired_bootstrap
from rcasa_2d.regime_analysis import _json_safe, boot_ci
from .cache import N_CONCEPTS, load_class_space, load_scene, scene_paths
from .features import FEATURE_NAMES, SOURCES, calibrated_probs, fit_mask, scene_features, source_correct
from .regime_analysis import metrics_from_iu, predict, predict_oracle, scene_iu
from .contextual_eval import PUBLISHED, BASELINE, ORACLE, predict_selection, switch_audit

PROB_VARIANTS = ("prob_avg", "prob_cal", "prob_global", "prob_ctx")
VARIANTS = (
    "dense_only", PUBLISHED, BASELINE, "rcasa_ctx_select",
    *PROB_VARIANTS, ORACLE,
)


def load_scene_with_prob(npz_path: str, gt_root: str) -> Optional[dict]:
    sc = load_scene(npz_path, gt_root, want_votes=True)
    if sc is None:
        return None
    with np.load(npz_path, allow_pickle=True) as z:
        if "d_prob" not in z.files:
            raise RuntimeError(f"{npz_path}: missing d_prob; backfill Stage 2 first")
        d_prob = np.asarray(z["d_prob"], dtype=np.float32)
        if d_prob.shape != (sc["n_points"], N_CONCEPTS):
            raise RuntimeError(
                f"{npz_path}: d_prob shape {d_prob.shape}, expected "
                f"({sc['n_points']}, {N_CONCEPTS})"
            )
        sc["d_prob"] = d_prob
        sc["s_pt_raw"] = np.asarray(z["s_pt"], dtype=np.int64)
        sc["s_concept_raw"] = np.asarray(z["s_concept"], dtype=np.int64)
        sc["s_val_raw"] = np.asarray(z["s_val"], dtype=np.float32)

    mass = sc["d_prob"].sum(axis=1)
    sc["d_prob_diag"] = dict(
        mean_mass=float(mass.mean()),
        min_mass=float(mass.min()),
        max_mass=float(mass.max()),
        argmax_agree=float((sc["d_prob"].argmax(axis=1) == np.asarray(sc["d_hyp"])).mean()),
    )
    return sc


def _sparse_prepare(sc: dict):
    pt = np.asarray(sc["s_pt_raw"], dtype=np.int64)
    cc = np.asarray(sc["s_concept_raw"], dtype=np.int64)
    vv = np.asarray(sc["s_val_raw"], dtype=np.float32)
    n = int(sc["n_points"])

    row_sum = np.bincount(pt, weights=vv, minlength=n).astype(np.float32)
    has = row_sum > 0.0
    if pt.size == 0:
        return pt, cc, vv, row_sum, has

    order = np.argsort(pt, kind="mergesort")
    pt, cc, vv = pt[order], cc[order], vv[order]
    vv = vv / np.maximum(row_sum[pt], 1e-12)
    return pt, cc, vv, row_sum, has


def _weights_for_rule(rule: str, sc: dict, p_hat, weights, r):
    n = int(sc["n_points"])
    has_s = np.asarray(sc["has_s"], dtype=bool)

    if rule == "prob_avg":
        wd = np.ones(n, dtype=np.float32)
        ws = np.zeros(n, dtype=np.float32)
        wd[has_s] = 0.5
        ws[has_s] = 0.5
    elif rule == "prob_cal":
        wd = np.nan_to_num(np.asarray(p_hat["dense"], dtype=np.float32), nan=0.0)
        ws = np.nan_to_num(np.asarray(p_hat["sparse"], dtype=np.float32), nan=0.0)
        ws[~has_s] = 0.0
    elif rule == "prob_global":
        wd = float(weights["dense"]) * np.nan_to_num(np.asarray(p_hat["dense"], dtype=np.float32), nan=0.0)
        ws = float(weights["sparse"]) * np.nan_to_num(np.asarray(p_hat["sparse"], dtype=np.float32), nan=0.0)
        ws[~has_s] = 0.0
    elif rule == "prob_ctx":
        wd = np.asarray(r["dense"], dtype=np.float32) * np.nan_to_num(np.asarray(p_hat["dense"], dtype=np.float32), nan=0.0)
        ws = np.asarray(r["sparse"], dtype=np.float32) * np.nan_to_num(np.asarray(p_hat["sparse"], dtype=np.float32), nan=0.0)
        ws[~has_s] = 0.0
    else:
        raise ValueError(rule)

    dead = (wd + ws) <= 1e-12
    wd[dead] = 1.0
    ws[dead] = 0.0
    return wd, ws


def predict_probability_fusion(rule: str, sc: dict, p_hat, weights, r,
                               chunk_size: int = 20_000) -> np.ndarray:
    d_prob = np.asarray(sc["d_prob"], dtype=np.float32)
    n = int(sc["n_points"])
    out = np.empty(n, dtype=np.int64)
    wd, ws = _weights_for_rule(rule, sc, p_hat, weights, r)
    pt, cc, sv, _, _ = _sparse_prepare(sc)

    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        fused = d_prob[lo:hi] * wd[lo:hi, None]
        a = np.searchsorted(pt, lo, side="left")
        b = np.searchsorted(pt, hi, side="left")
        if b > a:
            p_local = pt[a:b] - lo
            c_local = cc[a:b]
            v_local = sv[a:b] * ws[pt[a:b]]
            np.add.at(fused, (p_local, c_local), v_local)
        out[lo:hi] = fused.argmax(axis=1)
    return out


def run(cache_dir: str, gt_root: str, gfsvl_dir: str, out_dir: str = "",
        n_bins: int = 15, calibrator: str = "histogram", l2: float = 1.0,
        n_boot: int = 200, fit_cap: int = 500_000, limit: int = 0,
        chunk_size: int = 20_000, verbose: bool = True) -> dict:
    t_start = time.time()
    _, base_ids, novel_ids = load_class_space(gfsvl_dir)
    paths = scene_paths(cache_dir)
    if limit > 0:
        paths = paths[:limit]

    scenes, skipped = [], []
    for p in paths:
        sc = load_scene_with_prob(p, gt_root)
        (scenes if sc is not None else skipped).append(sc if sc is not None else p)
    if not scenes:
        raise SystemExit(f"no aligned scenes under {cache_dir}")

    for i, sc in enumerate(scenes):
        sc["is_fit"] = (i % 2 == 0)
    fit = [s for s in scenes if s["is_fit"]]
    ev = [s for s in scenes if not s["is_fit"]]

    conf_f = {s: [] for s in SOURCES}
    corr_f = {s: [] for s in SOURCES}
    for sc in fit:
        corr = source_correct(sc)
        for s in SOURCES:
            m = fit_mask(sc, s)
            conf = sc["d_conf"] if s == "dense" else sc["s_conf"]
            conf_f[s].append(np.asarray(conf)[m])
            corr_f[s].append(np.asarray(corr[s])[m])

    cal, cal_hist, weights, cal_report = {}, {}, {}, {}
    for s in SOURCES:
        cf = np.concatenate(conf_f[s]).astype(np.float64)
        rf = np.concatenate(corr_f[s]).astype(bool)
        cals = {
            "histogram": HistogramCalibrator(n_bins=n_bins).fit(cf, rf),
            "platt": PlattCalibrator().fit(cf, rf),
        }
        cal[s] = cals[calibrator]
        cal_hist[s] = cals["histogram"]
        a_fit = auroc(cf, rf)
        weights[s] = float(informedness(a_fit))
        cal_report[s] = dict(n_fit=int(cf.size), acc_fit=float(rf.mean()),
                             auroc_fit=float(a_fit), w_s=float(weights[s]),
                             calibrator=calibrator)

    X_f = {s: [] for s in SOURCES}
    y_f = {s: [] for s in SOURCES}
    for sc in fit:
        feats, _ = scene_features(sc, cal)
        corr = source_correct(sc)
        for s in SOURCES:
            m = fit_mask(sc, s)
            X_f[s].append(feats[s][m])
            y_f[s].append(corr[s][m])

    Xs, ys, fit_rows, fit_used = {}, {}, {}, {}
    for s in SOURCES:
        X = np.concatenate(X_f[s])
        y = np.concatenate(y_f[s]).astype(bool)
        fit_rows[s] = int(X.shape[0])
        if fit_cap > 0 and X.shape[0] > fit_cap:
            stride = X.shape[0] / float(fit_cap)
            idx = (np.arange(fit_cap) * stride).astype(np.int64)
            X, y = X[idx], y[idx]
        fit_used[s] = int(X.shape[0])
        Xs[s], ys[s] = X, y

    ctx = ContextualReliability(SOURCES, FEATURE_NAMES, l2=l2).fit(Xs, ys)
    if verbose:
        for s in SOURCES:
            if fit_used[s] < fit_rows[s]:
                print(f"[fit] {s}: {fit_used[s]:,} of {fit_rows[s]:,} rows used (deterministic even stride)")

    acc = {v: [np.zeros(N_CONCEPTS, np.int64), np.zeros(N_CONCEPTS, np.int64)] for v in VARIANTS}
    per_scene = {v: [] for v in VARIANTS}
    audits = {v: dict(n_valid=0, n_switch=0, beneficial=0, harmful=0, neutral=0) for v in VARIANTS}
    gate_ok = gate_n = 0

    for sc in ev:
        feats, p_hat = scene_features(sc, cal)
        p_hat_pub = calibrated_probs(sc, cal_hist)
        p_ctx = ctx.prob_correct({s: feats[s] for s in SOURCES})
        r = {s: local_informedness(p_ctx[s]) for s in SOURCES}

        for v in VARIANTS:
            if v == "dense_only":
                pred = np.asarray(sc["d_hyp"]).copy()
            elif v == PUBLISHED:
                pred = predict_selection(PUBLISHED, sc, p_hat_pub, weights, r)
                gate_n += 1
                gate_ok += int(np.array_equal(pred, predict("rcasa", sc, cal_hist)))
            elif v == BASELINE:
                pred = predict_selection(BASELINE, sc, p_hat, weights, r)
            elif v == "rcasa_ctx_select":
                pred = predict_selection("rcasa_ctx", sc, p_hat, weights, r)
            elif v in PROB_VARIANTS:
                pred = predict_probability_fusion(v, sc, p_hat, weights, r, chunk_size=chunk_size)
            elif v == ORACLE:
                pred = predict_oracle(v, sc)
            else:
                raise ValueError(v)

            i_, u_ = scene_iu(pred, sc["gt"], sc["valid"])
            acc[v][0] += i_
            acc[v][1] += u_
            per_scene[v].append((sc["scene"], False, i_.astype(np.float64), u_.astype(np.float64)))
            a = switch_audit(pred, sc)
            for k in audits[v]:
                audits[v][k] += a[k]

    official = {v: metrics_from_iu(acc[v][0], acc[v][1], base_ids, novel_ids) for v in VARIANTS}
    for v in VARIANTS:
        au = audits[v]
        official[v]["switch_rate"] = au["n_switch"] / max(au["n_valid"], 1)
        official[v]["beneficial"] = au["beneficial"]
        official[v]["harmful"] = au["harmful"]
        official[v]["neutral"] = au["neutral"]
        official[v]["net_switch_gain"] = au["beneficial"] - au["harmful"]
        official[v]["precision_of_switches"] = au["beneficial"] / max(au["n_switch"], 1)

    # Bootstrap against the published RCASA baseline
    boot = paired_bootstrap(
        per_scene,
        VARIANTS,
        base_ids,
        novel_ids,
        n_boot=n_boot,
        scope="all",
        ref=PUBLISHED,
    )

    # Direct paired bootstrap:
    # probability averaging vs contextual hard source selection
    boot_vs_ctx = paired_bootstrap(
        per_scene,
        VARIANTS,
        base_ids,
        novel_ids,
        n_boot=n_boot,
        scope="all",
        ref="rcasa_ctx_select",
    )

    hm = {v: official[v]["HM"] * 100.0 for v in VARIANTS}

    diag = [s["d_prob_diag"] for s in scenes]
    cache_diag = dict(
        mean_mass=float(np.mean([d["mean_mass"] for d in diag])),
        min_mass=float(np.min([d["min_mass"] for d in diag])),
        max_mass=float(np.max([d["max_mass"] for d in diag])),
        mean_argmax_agree=float(np.mean([d["argmax_agree"] for d in diag])),
    )

    comparisons = {}
    lo_ctx, hi_ctx = boot_ci(boot_vs_ctx, "prob_avg")
    comparisons["prob_avg_vs_rcasa_ctx_select"] = dict(
        prob_avg_hm=hm["prob_avg"],
        rcasa_ctx_select_hm=hm["rcasa_ctx_select"],
        gain_hm=hm["prob_avg"] - hm["rcasa_ctx_select"],
        ci=[lo_ctx, hi_ctx],
        significant=bool(
            lo_ctx is not None and (lo_ctx > 0 or hi_ctx < 0)
        ),
    )
    for v in ("rcasa_ctx_select", *PROB_VARIANTS):
        lo, hi = boot_ci(boot, v)
        comparisons[v] = dict(hm=hm[v], gain_vs_published=hm[v] - hm[PUBLISHED],
                              ci_vs_published=[lo, hi])
    comparisons["prob_ctx_vs_rcasa_ctx_select"] = dict(
        gain_hm=hm["prob_ctx"] - hm["rcasa_ctx_select"]
    )

    res = dict(
        official=official, hm=hm, calibration=cal_report, weights=weights,
        bootstrap=boot, 
        bootstrap_vs_rcasa_ctx_select=boot_vs_ctx,
        comparisons=comparisons,
        gate=dict(n=gate_n, ok=gate_ok, passed=bool(gate_n == gate_ok)),
        cache_probability_diagnostics=cache_diag,
        meta=dict(cache_dir=str(cache_dir), n_scenes=len(scenes), n_fit=len(fit), n_eval=len(ev),
                  eval_scenes=[s["scene"] for s in ev], skipped=[str(p) for p in skipped],
                  l2=l2, calibrator=calibrator, fit_cap=fit_cap, n_boot=n_boot,
                  chunk_size=chunk_size, runtime_s=float(time.time() - t_start)),
    )

    print_report(res)
    if out_dir:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        fp = p / "rcasa_3d_probability_fusion.json"
        fp.write_text(json.dumps(_json_safe(res), indent=2))
        print(f"\n[json] {fp}")
    return res


def print_report(res: dict) -> None:
    W = 108
    print("=" * W)
    print("RCASA-3D — probability-distribution fusion")
    print("=" * W)
    m = res["meta"]
    print(f"scenes: {m['n_scenes']} ({m['n_fit']} fit / {m['n_eval']} eval)   "
          f"200-way RegionPLC probabilities   chunk={m['chunk_size']:,}")
    g = res["gate"]
    print(f"[gate] published source-selection identity: {g['ok']}/{g['n']} "
          f"({'PASS' if g['passed'] else 'FAIL'})")
    d = res["cache_probability_diagnostics"]
    print(f"[cache] d_prob mass mean={d['mean_mass']:.6f} "
          f"range=[{d['min_mass']:.6f},{d['max_mass']:.6f}]   "
          f"mean argmax agreement={100*d['mean_argmax_agree']:.4f}%")
    print("-" * W)
    print("GFSS ladder (200-way prediction; 12-base / 45-novel scoring)")
    print(f"  {'rule':<22}{'Base':>8}{'Novel':>8}{'HM':>8}{'dHM(pub)':>11}{'95% CI vs pub':>20}{'switch':>10}")
    for v in VARIANTS:
        o = res["official"][v]
        lo, hi = boot_ci(res["bootstrap"], v)
        ci = "" if v == PUBLISHED or lo is None else f"[{lo:+.2f},{hi:+.2f}]"
        dh = "" if v == PUBLISHED else f"{res['hm'][v] - res['hm'][PUBLISHED]:+.2f}"
        print(f"  {v:<22}{100*o['base_mIoU']:8.2f}{100*o['novel_mIoU']:8.2f}{100*o['HM']:8.2f}"
              f"{dh:>11}{ci:>20}{100*o['switch_rate']:9.2f}%")
    print("-" * W)
    print(f"prob_ctx - rcasa_ctx_select = {res['comparisons']['prob_ctx_vs_rcasa_ctx_select']['gain_hm']:+.2f} HM")
    print("NOTE: developmental smoke run; freeze the rule before full ScanNet200 / ScanNet++ evaluation.")
    print("=" * W)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RCASA-3D probability-fusion evaluator.")
    root = os.environ.get("PEERJ_VISUALPROMPT_ROOT", "/path/to/VisualPromptGFSS")
    ap.add_argument("--cache_dir", default=f"{root}/rcasa/experiments/scannet200_full/pipeline_cache")
    ap.add_argument("--gt_root", default=f"{root}/cgs3d/GFS-VL/data/ScanNet200")
    ap.add_argument("--gfsvl_dir", default=f"{root}/cgs3d/GFS-VL")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--n_bins", type=int, default=15)
    ap.add_argument("--calibrator", choices=("histogram", "platt"), default="histogram")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--fit_cap", type=int, default=500_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk_size", type=int, default=20_000)
    a = ap.parse_args(argv)
    run(a.cache_dir, a.gt_root, a.gfsvl_dir, out_dir=a.out_dir,
        n_bins=a.n_bins, calibrator=a.calibrator, l2=a.l2,
        n_boot=a.bootstrap, fit_cap=a.fit_cap, limit=a.limit,
        chunk_size=a.chunk_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
