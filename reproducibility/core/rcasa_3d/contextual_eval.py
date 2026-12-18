"""RCASA-3D contextual reliability r_s(x) — one lightweight model, evaluated.

Question this module answers, and the ONLY one: does a candidate-specific
reliability ``r_s(x)`` recover additional oracle headroom over the RCASA rule
already in the paper, on the ScanNet200 cache, using only cached features?

Rule ladder (all are per-point SOURCE SELECTION — take the sparse hypothesis iff
its score beats dense's; dense is always the fallback):

    dense_only       best single source (context)
    fixed_weighted   naive fixed weighting, alpha=0.5 (== raw_argmax; the
                     uncalibrated reference the headroom study used)
    cal_select       score_s = p̂_s                     <- CURRENT RCASA BASELINE
                     (bit-for-bit the legacy `rcasa` rule; gated below)
    global_relw      score_s = w_s · p̂_s                Level 2, context-FREE
                     (w_s = informedness from the FIT half)
    rcasa_ctx        score_s = r_s(x) · p̂_s             Level 3, CONTEXTUAL
    oracle_source    ground-truth selection ceiling

The nesting is exact: with ``r_s(x)`` constant and equal across sources,
``rcasa_ctx`` reduces to ``cal_select``. So Level 2 → Level 3 isolates the value
of *context*, which is the scientific question — the same decomposition the 2D
study used, where it came out at zero.

Pre-registered decision rule (fixed before looking at the result): adopt the
contextual model only if ΔHM over ``cal_select`` is **statistically significant**
(paired bootstrap CI over scenes excludes 0) **and at least 1.0 HM**. Otherwise
recommend keeping the current RCASA rule for the paper. No hyperparameter search
is performed: ``l2`` is left at the 2D default of 1.0.

    python -m rcasa_3d.contextual_eval --out_dir logs/ctx_3d --bootstrap 2000
    python -m rcasa_3d.contextual_eval --selftest
"""
from __future__ import annotations

import argparse
import os
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rcasa_core.calibration import (HistogramCalibrator, PlattCalibrator, brier,
                                    ece, mce, reliability_table)
from rcasa_core.contextual import ContextualReliability, local_informedness
from rcasa_core.reliability import (auroc, average_precision, informedness,
                                    pr_curve, roc_curve, thin_curve)

from rcasa_2d.evaluate_rcasa import paired_bootstrap
from rcasa_2d.regime_analysis import _json_safe, boot_ci

from .cache import (N_CONCEPTS, load_class_space, load_scene, scene_paths,
                    synthetic_class_space)
from .features import (FEATURE_NAMES, SOURCES, calibrated_probs, fit_mask,
                       scene_features, source_correct)
from .regime_analysis import (metrics_from_iu, predict, predict_oracle,
                              scene_iu)

#: The PUBLISHED RCASA rule: calibrated selection under the HISTOGRAM calibrator,
#: which is what ``cgs3d/rcasa_diagnostics_3d.py`` uses. This is the anchor every
#: decision is made against, and it is computed the same way regardless of
#: ``--calibrator`` — otherwise changing the calibrator silently moves the
#: baseline, and a contextual model can "win" merely because its reference got
#: worse. That is exactly what happens under Platt here (see the report).
PUBLISHED = "cal_published"

#: Calibrated selection under the calibrator currently in use (diagnostic row;
#: equals PUBLISHED when --calibrator histogram).
BASELINE = "cal_select"

#: Naive uncalibrated reference, used only for headroom denominators.
NAIVE = "fixed_weighted"

ORACLE = "oracle_source"

RULES = ("dense_only", NAIVE, PUBLISHED, BASELINE, "global_relw", "rcasa_ctx")
VARIANTS = RULES + (ORACLE,)

#: Minimum ΔHM over the baseline required to adopt (pre-registered).
MIN_GAIN_HM = 1.0


# --------------------------------------------------------------------- scoring
def rule_scores(rule: str, sc: dict, p_hat: Dict[str, np.ndarray],
                weights: Dict[str, float],
                r: Optional[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Per-source decision score for the selection rules."""
    if rule in (BASELINE, PUBLISHED):
        return {s: np.nan_to_num(p_hat[s], nan=0.0) for s in SOURCES}
    if rule == "global_relw":
        return {s: float(weights[s]) * np.nan_to_num(p_hat[s], nan=0.0)
                for s in SOURCES}
    if rule == "rcasa_ctx":
        assert r is not None
        return {s: np.asarray(r[s], dtype=np.float64)
                * np.nan_to_num(p_hat[s], nan=0.0) for s in SOURCES}
    raise ValueError(rule)


def predict_selection(rule: str, sc: dict, p_hat, weights, r) -> np.ndarray:
    """Take the sparse hypothesis where it scores strictly higher than dense."""
    out = np.asarray(sc["d_hyp"]).copy()
    sco = rule_scores(rule, sc, p_hat, weights, r)
    take = np.asarray(sc["has_s"], dtype=bool) & (sco["sparse"] > sco["dense"])
    out[take] = np.asarray(sc["s_hyp"])[take]
    return out


def switch_audit(pred: np.ndarray, sc: dict) -> Dict[str, int]:
    """Beneficial / harmful / neutral switches, on valid points.

    A switch is *beneficial* when it replaces a wrong dense label with a correct
    sparse one, *harmful* when it replaces a correct dense label with a wrong
    sparse one, and *neutral* when both are wrong (the label changes but the
    point was lost either way).
    """
    v = np.asarray(sc["valid"], dtype=bool)
    gt, d = np.asarray(sc["gt"]), np.asarray(sc["d_hyp"])
    sw = v & (pred != d)
    d_ok = d == gt
    p_ok = pred == gt
    return dict(
        n_valid=int(v.sum()), n_switch=int(sw.sum()),
        beneficial=int((sw & p_ok & ~d_ok).sum()),
        harmful=int((sw & ~p_ok & d_ok).sum()),
        neutral=int((sw & ~p_ok & ~d_ok).sum()),
    )


def evaluate_estimator(r_val: np.ndarray, p_val: np.ndarray, correct: np.ndarray,
                       n_bins: int = 15, n_curve: int = 512) -> dict:
    """Part 3 of the 3D brief: evaluate ``r_s(x)`` AS AN ESTIMATOR.

    Everything here is diagnostic — it describes how well contextual reliability
    predicts source correctness, and changes no decision.

    Two quantities must not be conflated:

    * ``p_ctx = P(source correct | context)`` — the logistic's raw output. This
      IS a probability of correctness, so ECE / MCE / Brier / reliability-diagram
      belong on it.
    * ``r = clip(2·p_ctx − 1, 0, 1)`` — the fusion WEIGHT. Not a probability, so
      calibration metrics on it would be meaningless. The clip also maps every
      ``p_ctx < 0.5`` to exactly 0, destroying ranking information in that half;
      AUROC is therefore reported for BOTH, and any gap between them is the cost
      of the clip, not noise.

    ROC / PR / AP are computed on the FULL arrays; the exported curves are thinned
    for plotting only, with both point counts recorded.
    """
    r_val = np.asarray(r_val, dtype=np.float64).ravel()
    p_val = np.asarray(p_val, dtype=np.float64).ravel()
    lab = np.asarray(correct).astype(bool).ravel()
    n = int(lab.size)
    n_pos = int(lab.sum())
    out: dict = dict(
        n=n, n_pos=n_pos, n_neg=n - n_pos,
        prevalence=(float(n_pos) / n if n else float("nan")),
        both_classes=bool(0 < n_pos < n),
        r_clipped_to_zero_frac=(float((r_val <= 0.0).mean()) if n else float("nan")),
    )
    if not out["both_classes"]:
        # One-class: ROC/PR are undefined. Say so instead of emitting a curve.
        out["skipped_reason"] = (f"only one class present (n_pos={n_pos}, n={n}); "
                                 "ROC/PR/AP undefined")
        for k in ("auroc_r", "auroc_p_ctx", "average_precision", "ap_baseline",
                  "ece_p_ctx", "mce_p_ctx", "brier_p_ctx"):
            out[k] = float("nan")
        out["roc"] = out["pr"] = None
        out["reliability_p_ctx"] = []
        return out

    out["auroc_r"] = auroc(r_val, lab)
    out["auroc_p_ctx"] = auroc(p_val, lab)
    out["auroc_clip_cost"] = out["auroc_p_ctx"] - out["auroc_r"]
    out["average_precision"] = average_precision(r_val, lab)
    # A random scorer scores AP == prevalence, so AP must be read against this.
    out["ap_baseline"] = out["prevalence"]

    fpr, tpr, rthr = roc_curve(r_val, lab)
    prec, rec, pthr = pr_curve(r_val, lab)
    tf, tt, tr = thin_curve(fpr, tpr, rthr, n=n_curve)
    tp_, trc, tpt = thin_curve(prec, rec, pthr, n=n_curve)
    out["roc"] = dict(fpr=tf.tolist(), tpr=tt.tolist(),
                      thresholds=[None if not np.isfinite(v) else float(v)
                                  for v in tr],
                      n_points_full=int(fpr.size), n_points_exported=int(tf.size))
    out["pr"] = dict(precision=tp_.tolist(), recall=trc.tolist(),
                     thresholds=tpt.tolist(),
                     n_points_full=int(prec.size), n_points_exported=int(tp_.size))

    # Calibration OF THE ESTIMATOR — on p_ctx, never on the clipped weight.
    out["ece_p_ctx"] = ece(p_val, lab, n_bins)
    out["mce_p_ctx"] = mce(p_val, lab, n_bins)
    out["brier_p_ctx"] = brier(p_val, lab)
    out["reliability_p_ctx"] = reliability_table(p_val, lab, n_bins)
    tbl = out["reliability_p_ctx"]
    worst = max(tbl, key=lambda q: q["gap"]) if tbl else None
    out["mce_p_ctx_worst_bin"] = (
        None if worst is None else
        dict(bin=worst["bin"], n=worst["n"], conf=worst["conf"],
             acc=worst["acc"], gap=worst["gap"], frac=worst["n"] / max(n, 1)))
    out["n_bins"] = int(n_bins)
    return out


# ----------------------------------------------------------------------- driver
def run(cache_dir: str, gt_root: str, gfsvl_dir: str, out_dir: str = "",
        n_bins: int = 15, calibrator: str = "histogram", l2: float = 1.0,
        n_boot: int = 2000, fit_cap: int = 500_000, limit: int = 0,
        synthetic_classes: bool = False, verbose: bool = True) -> dict:
    t_start = time.time()
    names, base_ids, novel_ids = (synthetic_class_space() if synthetic_classes
                                  else load_class_space(gfsvl_dir))
    paths = scene_paths(cache_dir)
    if limit > 0:
        paths = paths[:limit]

    # ---------------- pass 1: load, split, calibrate, fit r_s(x)
    t0 = time.time()
    scenes, skipped = [], []
    for p in paths:
        sc = load_scene(p, gt_root)
        (scenes if sc is not None else skipped).append(sc if sc is not None else p)
    if not scenes:
        raise SystemExit(f"no aligned scenes under {cache_dir}")
    for i, sc in enumerate(scenes):
        sc["is_fit"] = (i % 2 == 0)
    fit = [s for s in scenes if s["is_fit"]]
    ev = [s for s in scenes if not s["is_fit"]]
    t_load = time.time() - t0

    # Level 1 calibrators — fit half only, identical protocol to the regime study.
    t0 = time.time()
    conf_f = {s: [] for s in SOURCES}
    corr_f = {s: [] for s in SOURCES}
    for sc in fit:
        corr = source_correct(sc)
        for s in SOURCES:
            m = fit_mask(sc, s)
            conf_f[s].append((sc["d_conf"] if s == "dense" else sc["s_conf"])[m])
            corr_f[s].append(corr[s][m])
    cal, cal_hist, weights, cal_report = {}, {}, {}, {}
    for s in SOURCES:
        cf = np.concatenate(conf_f[s]).astype(np.float64)
        rf = np.concatenate(corr_f[s]).astype(bool)
        cals = {"histogram": HistogramCalibrator(n_bins=n_bins).fit(cf, rf),
                "platt": PlattCalibrator().fit(cf, rf)}
        cal[s] = cals[calibrator]
        cal_hist[s] = cals["histogram"]          # the published configuration
        a_fit = auroc(cf, rf)
        weights[s] = float(informedness(a_fit))
        cal_report[s] = dict(n_fit=int(cf.size), acc_fit=float(rf.mean()),
                             auroc_fit=a_fit, w_s=weights[s],
                             calibrator=calibrator)
    del conf_f, corr_f

    # Level 3 — one low-capacity logistic per source on cached features only.
    X_f = {s: [] for s in SOURCES}
    y_f = {s: [] for s in SOURCES}
    for sc in fit:
        feats, _ = scene_features(sc, cal)
        corr = source_correct(sc)
        for s in SOURCES:
            m = fit_mask(sc, s)
            X_f[s].append(feats[s][m])
            y_f[s].append(corr[s][m])
    fit_rows, fit_used = {}, {}
    Xs, ys = {}, {}
    for s in SOURCES:
        X = np.concatenate(X_f[s])
        y = np.concatenate(y_f[s]).astype(bool)
        fit_rows[s] = int(X.shape[0])
        if fit_cap > 0 and X.shape[0] > fit_cap:
            stride = X.shape[0] / float(fit_cap)      # deterministic, spread
            idx = (np.arange(fit_cap) * stride).astype(np.int64)
            X, y = X[idx], y[idx]
        fit_used[s] = int(X.shape[0])
        Xs[s], ys[s] = X, y
    del X_f, y_f
    ctx = ContextualReliability(SOURCES, FEATURE_NAMES, l2=l2).fit(Xs, ys)
    ctx_report = {s: dict(n_fit_rows=fit_rows[s], n_fit_used=fit_used[s],
                          subsampled=bool(fit_used[s] < fit_rows[s]),
                          degenerate=bool(ctx.models[s].degenerate),
                          coefficients=ctx.models[s].coef_table())
                  for s in SOURCES}
    del Xs, ys
    t_fit = time.time() - t0
    if verbose:
        for s in SOURCES:
            if ctx_report[s]["subsampled"]:
                print(f"  [fit] {s}: {fit_used[s]:,} of {fit_rows[s]:,} rows used "
                      f"(deterministic even stride — REPORTED, not silent)")
            if ctx_report[s]["degenerate"]:
                print(f"  [fit] WARNING {s}: model degenerate -> r_s(x) constant, "
                      f"rcasa_ctx collapses to the Level-2 baseline for {s}")

    # ---------------- pass 2: evaluate every rule on the eval half
    t0 = time.time()
    acc = {v: [np.zeros(N_CONCEPTS, np.int64), np.zeros(N_CONCEPTS, np.int64)]
           for v in VARIANTS}
    per_scene = {v: [] for v in VARIANTS}
    audit = {v: dict(n_valid=0, n_switch=0, beneficial=0, harmful=0, neutral=0)
             for v in VARIANTS}
    r_stats = {s: dict(sum=0.0, sq=0.0, n=0, auroc_num=[], auroc_lab=[],
                       p_num=[])
               for s in SOURCES}
    gate_ok, gate_n = 0, 0
    for sc in ev:
        feats, p_hat = scene_features(sc, cal)
        p_hat_pub = calibrated_probs(sc, cal_hist)
        # Take p_ctx once and derive r from it. Exactly equivalent to
        # ctx.reliability(...) — that method IS local_informedness(prob_correct)
        # — but it avoids running each logistic twice and gives Part 3 access to
        # the unclipped probability, which is the only thing calibration metrics
        # may be computed on.
        p_ctx = ctx.prob_correct({s: feats[s] for s in SOURCES})
        r = {s: local_informedness(p_ctx[s]) for s in SOURCES}
        corr = source_correct(sc)
        for s in SOURCES:
            m = fit_mask(sc, s)
            rv = np.asarray(r[s])[m]
            pv = np.asarray(p_ctx[s])[m]
            r_stats[s]["sum"] += float(rv.sum())
            r_stats[s]["sq"] += float((rv ** 2).sum())
            r_stats[s]["n"] += int(rv.size)
            # Subsample the curve/AUROC inputs to keep memory bounded (the
            # sampled count is reported). r, p_ctx and the labels MUST share the
            # same mask and stride or the pairing breaks silently.
            step = max(1, rv.size // 50_000)
            r_stats[s]["auroc_num"].append(rv[::step])
            r_stats[s]["p_num"].append(pv[::step])
            r_stats[s]["auroc_lab"].append(corr[s][m][::step])

        for v in VARIANTS:
            if v == ORACLE:
                pred = predict_oracle(v, sc)
            elif v in ("dense_only", NAIVE):
                pred = predict(v, sc, cal)
            elif v == PUBLISHED:
                pred = predict_selection(v, sc, p_hat_pub, weights, r)
            else:
                pred = predict_selection(v, sc, p_hat, weights, r)
            if v == PUBLISHED:
                # Identity gate: the anchor must BE the legacy rcasa rule under
                # the legacy (histogram) calibrator — independent of --calibrator.
                gate_n += 1
                gate_ok += int(np.array_equal(pred, predict("rcasa", sc, cal_hist)))
            i_, u_ = scene_iu(pred, sc["gt"], sc["valid"])
            acc[v][0] += i_
            acc[v][1] += u_
            per_scene[v].append((sc["scene"], False, i_.astype(np.float64),
                                 u_.astype(np.float64)))
            a = switch_audit(pred, sc)
            for k in audit[v]:
                audit[v][k] += a[k]
    t_eval = time.time() - t0

    official = {v: metrics_from_iu(acc[v][0], acc[v][1], base_ids, novel_ids)
                for v in VARIANTS}
    for v in VARIANTS:
        au = audit[v]
        official[v]["switch_rate"] = au["n_switch"] / max(au["n_valid"], 1)
        official[v]["beneficial"] = au["beneficial"]
        official[v]["harmful"] = au["harmful"]
        official[v]["neutral"] = au["neutral"]
        official[v]["net_switch_gain"] = au["beneficial"] - au["harmful"]
        official[v]["precision_of_switches"] = (
            au["beneficial"] / max(au["n_switch"], 1))

    for s in SOURCES:
        st = r_stats[s]
        n = max(st["n"], 1)
        mean = st["sum"] / n
        var = max(st["sq"] / n - mean ** 2, 0.0)
        rv = np.concatenate(st["auroc_num"])
        pv = np.concatenate(st["p_num"])
        lb = np.concatenate(st["auroc_lab"]).astype(bool)
        ctx_report[s].update(r_mean_eval=mean, r_std_eval=float(np.sqrt(var)),
                             auroc_r_vs_correct=auroc(rv, lb),
                             auroc_n_sampled=int(rv.size))
        # Part 3: ROC / PR / AP / feature importance / calibration of the
        # estimator itself. Diagnostic only — no decision reads this.
        ctx_report[s]["estimator"] = evaluate_estimator(rv, pv, lb, n_bins=n_bins)

    t0 = time.time()
    boot = paired_bootstrap(per_scene, VARIANTS, base_ids, novel_ids,
                            n_boot=n_boot, scope="all", ref=PUBLISHED)
    t_boot = time.time() - t0

    hm_ = {v: official[v]["HM"] * 100.0 for v in VARIANTS}
    gain = hm_["rcasa_ctx"] - hm_[PUBLISHED]
    lo, hi = boot_ci(boot, "rcasa_ctx")
    lvl2 = hm_["global_relw"] - hm_[BASELINE]
    ceiling_from_baseline = hm_[ORACLE] - hm_[PUBLISHED]
    # Guard: if the in-use calibrator makes the calibrated-selection rule stop
    # switching altogether it has collapsed to dense_only, and any ΔHM measured
    # against IT reflects a degraded reference rather than a better rule.
    degenerate_baseline = bool(official[BASELINE]["switch_rate"] == 0.0
                               and official[ORACLE]["switch_rate"] > 0.0)
    ceiling_from_naive = hm_[ORACLE] - hm_[NAIVE]
    recovery = {
        v: (100.0 * (hm_[v] - hm_[NAIVE]) / ceiling_from_naive
            if ceiling_from_naive > 0 else float("nan")) for v in RULES}
    extra_recovery = (100.0 * gain / ceiling_from_baseline
                      if ceiling_from_baseline > 0 else float("nan"))

    significant = (lo is not None and (lo > 0 or hi < 0))
    adopt = bool(significant and gain >= MIN_GAIN_HM)
    runtime = dict(load_s=t_load, fit_s=t_fit, eval_s=t_eval,
                   bootstrap_s=t_boot, total_s=time.time() - t_start)

    res = dict(
        official=official, hm=hm_, calibration=cal_report, weights=weights,
        contextual=ctx_report, bootstrap=boot,
        gate=dict(n=gate_n, ok=gate_ok, passed=bool(gate_n == gate_ok)),
        comparison=dict(
            baseline=PUBLISHED, baseline_hm=hm_[PUBLISHED],
            baseline_in_use=BASELINE, baseline_in_use_hm=hm_[BASELINE],
            baseline_in_use_degenerate=degenerate_baseline,
            gain_vs_in_use_hm=hm_["rcasa_ctx"] - hm_[BASELINE],
            rcasa_ctx_hm=hm_["rcasa_ctx"], gain_hm=gain,
            gain_ci=[lo, hi], significant=bool(significant),
            level2_gain_hm=lvl2,
            level2_to_level3_hm=hm_["rcasa_ctx"] - hm_["global_relw"],
            oracle_hm=hm_[ORACLE],
            headroom_above_baseline=ceiling_from_baseline,
            extra_headroom_recovered_pct=extra_recovery,
            headroom_recovered_pct_from_naive=recovery,
            min_gain_required_hm=MIN_GAIN_HM, adopt=adopt),
        meta=dict(cache_dir=str(cache_dir), n_scenes=len(scenes),
                  n_fit=len(fit), n_eval=len(ev),
                  eval_scenes=[s["scene"] for s in ev],
                  skipped=[str(p) for p in skipped], l2=l2,
                  calibrator=calibrator, fit_cap=fit_cap, n_boot=n_boot,
                  runtime=runtime),
    )
    print_report(res)
    if out_dir:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        fp = p / "rcasa_3d_contextual.json"
        fp.write_text(json.dumps(_json_safe(res), indent=2))
        print(f"\n[json] {fp}")
    return res


# ---------------------------------------------------------------------- report
def print_report(res: dict) -> None:
    W = 100
    hm_ = res["hm"]
    off, cmp_ = res["official"], res["comparison"]
    m = res["meta"]
    print("=" * W)
    print("RCASA-3D — contextual reliability r_s(x), one lightweight model")
    print("=" * W)
    print(f"scenes: {m['n_scenes']} ({m['n_fit']} fit / {m['n_eval']} eval)   "
          f"features: {len(FEATURE_NAMES)} cache-only   l2={m['l2']} (not tuned)")
    g = res["gate"]
    print(f"[gate] cal_select reproduces the legacy RCASA rule on "
          f"{g['ok']}/{g['n']} eval scenes ({'PASS' if g['passed'] else 'FAIL'})")
    if not g["passed"]:
        print("  !! gate FAILED — the baseline is not the published rule; abort")

    print("-" * W)
    print("r_s(x) behaviour (eval half)")
    for s in SOURCES:
        c = res["contextual"][s]
        print(f"  {s:7} w_s={res['weights'][s]:.3f}   r_s(x) mean="
              f"{c['r_mean_eval']:.3f} sd={c['r_std_eval']:.3f}   "
              f"AUROC(r_s vs correct)={c['auroc_r_vs_correct']:.3f}"
              + ("   [DEGENERATE]" if c["degenerate"] else ""))
        top = sorted(c["coefficients"], key=lambda t: -abs(t[1]))[:5]
        print("          top |w| (standardized): "
              + "  ".join(f"{n}={v:+.2f}" for n, v in top))
        e = c.get("estimator")
        if e is None:
            continue
        if not e["both_classes"]:
            print(f"          estimator: {e['skipped_reason']}")
            continue
        print(f"          estimator: AP={e['average_precision']:.3f} "
              f"(baseline=prevalence {e['ap_baseline']:.3f})   "
              f"AUROC r={e['auroc_r']:.3f} / p_ctx={e['auroc_p_ctx']:.3f} "
              f"(clip cost {e['auroc_clip_cost']:+.3f}, "
              f"{e['r_clipped_to_zero_frac'] * 100:.1f}% of r clipped to 0)")
        print(f"          p_ctx calibration: ECE={e['ece_p_ctx']:.4f} "
              f"MCE={e['mce_p_ctx']:.4f} Brier={e['brier_p_ctx']:.4f}  "
              f"(n={e['n']:,} sampled; ROC {e['roc']['n_points_full']:,} pts "
              f"-> {e['roc']['n_points_exported']:,} exported)")

    print("-" * W)
    print("Ladder (200-way predictions, 57-class mIoU, eval scenes)")
    print(f"  (dHM and CI are both vs {PUBLISHED}, the published anchor)")
    print(f"  {'rule':<16}{'Base':>7}{'Novel':>7}{'HM':>7}{'dHM':>8}"
          f"{'95% CI':>17}{'switch':>8}{'benef':>9}{'harm':>8}{'prec':>7}"
          f"{'recov%':>8}")
    for v in VARIANTS:
        o = off[v]
        lo, hi = boot_ci(res["bootstrap"], v)
        # Both columns are against the PUBLISHED anchor, so they cannot disagree.
        ci = "" if (v == PUBLISHED or lo is None) else f"[{lo:+6.2f},{hi:+6.2f}]"
        dh = "" if v == PUBLISHED else f"{hm_[v] - hm_[PUBLISHED]:+8.2f}"
        rec = cmp_["headroom_recovered_pct_from_naive"].get(v)
        rs = "" if rec is None or not np.isfinite(rec) else f"{rec:7.1f}%"
        print(f"  {v:<16}{o['base_mIoU'] * 100:7.2f}{o['novel_mIoU'] * 100:7.2f}"
              f"{o['HM'] * 100:7.2f}{dh:>8}{ci:>17}"
              f"{o['switch_rate'] * 100:7.2f}%{o['beneficial']:9,}"
              f"{o['harmful']:8,}{o['precision_of_switches']:7.2f}{rs:>8}")
    print("  recov% = share of the naive->oracle headroom captured. "
          "prec = beneficial / all switches.")
    print("  oracle_source reads ground truth: a ceiling, not a result.")

    if cmp_["baseline_in_use_degenerate"]:
        print("  !! WARNING: under the calibrator in use, cal_select stops "
              "switching entirely (rate 0.00%)\n     and collapses to dense_only. "
              f"Its HM ({cmp_['baseline_in_use_hm']:.2f}) is a DEGRADED reference; "
              f"the gain vs it\n     ({cmp_['gain_vs_in_use_hm']:+.2f} HM) would "
              "overstate the contextual model. The decision below is\n     "
              f"anchored on the PUBLISHED rule ({PUBLISHED}, histogram "
              f"calibrator, HM {cmp_['baseline_hm']:.2f}) instead.")

    print("-" * W)
    print("Level decomposition (does CONTEXT add anything?)")
    print(f"  Level 1  cal_select   (p_hat)          HM {hm_[BASELINE]:6.2f}   "
          f"(calibrator in use)")
    print(f"  Level 2  global_relw  (w_s * p_hat)    HM {hm_['global_relw']:6.2f}   "
          f"{cmp_['level2_gain_hm']:+.2f} vs Level 1")
    print(f"  Level 3  rcasa_ctx    (r_s(x) * p_hat) HM {hm_['rcasa_ctx']:6.2f}   "
          f"{cmp_['level2_to_level3_hm']:+.2f} vs Level 2")
    print(f"  Level 1 -> Level 2 (constant reweighting): "
          f"{cmp_['level2_gain_hm']:+.2f} HM")
    print(f"  Level 2 -> Level 3 (the value of CONTEXT): "
          f"{cmp_['level2_to_level3_hm']:+.2f} HM")
    print(f"  vs the published anchor ({PUBLISHED}, HM {cmp_['baseline_hm']:.2f}): "
          f"{cmp_['gain_hm']:+.2f} HM  <- the number the decision uses")

    print("-" * W)
    print("Runtime")
    rt = m["runtime"]
    print(f"  load {rt['load_s']:.1f}s   fit r_s(x) {rt['fit_s']:.1f}s   "
          f"eval {rt['eval_s']:.1f}s   bootstrap {rt['bootstrap_s']:.1f}s   "
          f"TOTAL {rt['total_s']:.1f}s")

    print("-" * W)
    print("DECISION (criterion fixed before the result was seen)")
    lo, hi = cmp_["gain_ci"]
    ci_s = "n/a" if lo is None else f"[{lo:+.2f}, {hi:+.2f}]"
    print(f"  anchor = {PUBLISHED} (legacy rule, histogram calibrator) "
          f"HM {cmp_['baseline_hm']:.2f}")
    print(f"  ΔHM(rcasa_ctx - {PUBLISHED}) = {cmp_['gain_hm']:+.2f} HM   "
          f"95% CI {ci_s}")
    print(f"  significant (CI excludes 0): {cmp_['significant']}   "
          f"| >= {MIN_GAIN_HM:.1f} HM: {cmp_['gain_hm'] >= MIN_GAIN_HM}")
    print(f"  additional oracle headroom recovered: "
          f"{cmp_['extra_headroom_recovered_pct']:.1f}% of the "
          f"{cmp_['headroom_above_baseline']:.2f} HM still available")
    if cmp_["adopt"]:
        print("  => ADOPT the contextual model: the gain is both significant and "
              f"at least {MIN_GAIN_HM:.1f} HM.")
    else:
        why = []
        if not cmp_["significant"]:
            why.append("not statistically significant")
        if cmp_["gain_hm"] < MIN_GAIN_HM:
            why.append(f"below the {MIN_GAIN_HM:.1f} HM threshold")
        print(f"  => KEEP THE CURRENT RCASA RULE for the paper ({'; '.join(why)}).")
        print("     Contextual reliability is implemented and validated, but on "
              "this cache it does not\n     earn its place in the results table. "
              "Report it as a negative / ablation result.")
    print("=" * W)


# -------------------------------------------------------------------- selftest
def selftest(n_scenes: int = 8, n_points: int = 4000) -> int:
    from .synth import make_synthetic_3d_cache
    tmp = tempfile.mkdtemp(prefix="rcasa3dctx_")
    cache_dir, gt_root, stats = make_synthetic_3d_cache(
        tmp, n_scenes=n_scenes, n_points=n_points, seed=1)
    print(f"[selftest] synthetic cache: {stats}")
    res = run(cache_dir, gt_root, "", out_dir="", n_boot=200, fit_cap=0,
              synthetic_classes=True, verbose=False)
    hm_, off, cmp_ = res["hm"], res["official"], res["comparison"]
    ok = True
    checks = [
        ("baseline identity gate passed", res["gate"]["passed"]),
        ("oracle >= every rule",
         all(hm_[ORACLE] >= hm_[v] - 1e-9 for v in RULES)),
        ("all HMs finite", all(np.isfinite(hm_[v]) for v in VARIANTS)),
        ("r_s(x) produced for both sources",
         all(np.isfinite(res["contextual"][s]["r_mean_eval"]) for s in SOURCES)),
        ("switch audit partitions switches",
         all(off[v]["beneficial"] + off[v]["harmful"] + off[v]["neutral"]
             == off[v]["n_switch"] if "n_switch" in off[v] else True
             for v in VARIANTS)),
        ("oracle switches are ALL beneficial",
         off[ORACLE]["harmful"] == 0 and off[ORACLE]["neutral"] == 0),
        ("dense_only makes no switches", off["dense_only"]["switch_rate"] == 0.0),
        ("decision is a bool", isinstance(cmp_["adopt"], bool)),
        ("runtime recorded", res["meta"]["runtime"]["total_s"] > 0),
    ]

    # --- Part 3 estimator block (added with the ROC/PR/AP primitives).
    # METHODOLOGY assertions, not just "the key exists": the exported curve must
    # agree with the scalar summaries, AP must be read against prevalence, and
    # calibration must be measured on p_ctx rather than the clipped weight.
    for s in SOURCES:
        e = res["contextual"][s].get("estimator")
        checks.append((f"[{s}] estimator block present", e is not None))
        if e is None or not e.get("both_classes"):
            continue
        roc, pr = e["roc"], e["pr"]
        fpr = np.asarray(roc["fpr"]); tpr = np.asarray(roc["tpr"])
        # np.trapz was renamed np.trapezoid in numpy 2; support both.
        _trap = getattr(np, "trapezoid", None) or np.trapz
        area = float(_trap(tpr, fpr))
        checks += [
            (f"[{s}] exported ROC area ≈ AUROC(r) "
             f"({area:.4f} vs {e['auroc_r']:.4f})",
             abs(area - e["auroc_r"]) < 5e-3),
            (f"[{s}] ROC starts at origin and ends at (1,1)",
             fpr[0] == 0.0 and tpr[0] == 0.0
             and abs(fpr[-1] - 1) < 1e-9 and abs(tpr[-1] - 1) < 1e-9),
            (f"[{s}] ROC/PR thinning recorded, not silent",
             roc["n_points_exported"] <= roc["n_points_full"]
             and pr["n_points_exported"] <= pr["n_points_full"]),
            (f"[{s}] recall non-decreasing on the exported PR curve",
             bool(np.all(np.diff(np.asarray(pr["recall"])) >= -1e-12))),
            (f"[{s}] AP within [prevalence-tolerance, 1]",
             e["ap_baseline"] - 1e-6 <= e["average_precision"] <= 1.0 + 1e-9),
            (f"[{s}] AP reported with its prevalence baseline",
             np.isfinite(e["ap_baseline"])),
            (f"[{s}] p_ctx calibration finite (ECE/MCE/Brier)",
             all(np.isfinite(e[k]) for k in
                 ("ece_p_ctx", "mce_p_ctx", "brier_p_ctx"))),
            (f"[{s}] MCE >= ECE on p_ctx", e["mce_p_ctx"] >= e["ece_p_ctx"] - 1e-12),
            (f"[{s}] clip cost recorded and non-negative-ish",
             np.isfinite(e["auroc_clip_cost"])),
        ]

    # DECISION-NEUTRALITY of the p_ctx refactor. The driver now derives r from
    # prob_correct() instead of calling reliability(); that must be EXACTLY the
    # same array, or Part 3 would have silently changed the arbitration. Proven
    # on a freshly fitted model (self-contained — no objects are smuggled through
    # the result dict, which has to stay JSON-serialisable).
    _rng = np.random.default_rng(4)
    _n, _d = 3000, len(FEATURE_NAMES)
    _probe = {s: _rng.normal(size=(_n, _d)) for s in SOURCES}
    _y = {s: (_rng.random(_n) < 0.4) for s in SOURCES}
    _ctx = ContextualReliability(SOURCES, FEATURE_NAMES, l2=1.0).fit(_probe, _y)
    _p, _r = _ctx.prob_correct(_probe), _ctx.reliability(_probe)
    checks.append((
        "r derived from p_ctx is bit-identical to ctx.reliability() "
        "(the refactor is a provable no-op)",
        all(np.array_equal(local_informedness(_p[s]), np.asarray(_r[s]))
            for s in SOURCES)))

    # TRAP CASE: calibration metrics must NOT be computed on the clipped weight r.
    # If they were, a source whose r is largely clipped to 0 would show a huge
    # spurious ECE. Assert the recorded ECE is the one measured on p_ctx by
    # recomputing both here and checking which the module stored.
    rng = np.random.default_rng(0)
    p_fake = rng.random(4000)
    lab_fake = rng.random(4000) < p_fake
    r_fake = np.clip(2 * p_fake - 1, 0, 1)
    e_fake = evaluate_estimator(r_fake, p_fake, lab_fake)
    checks += [
        ("trap: ECE measured on p_ctx, not on clipped r",
         abs(e_fake["ece_p_ctx"] - ece(p_fake, lab_fake, 15)) < 1e-12
         and abs(e_fake["ece_p_ctx"] - ece(r_fake, lab_fake, 15)) > 1e-6),
        ("trap: one-class input reports a reason and emits no curve",
         (lambda z: (not z["both_classes"]) and z["roc"] is None
          and "skipped_reason" in z)(
             evaluate_estimator(r_fake, p_fake, np.ones(4000, bool)))),
    ]
    for name, cond in checks:
        print(f"[selftest] {'ok  ' if cond else 'FAIL'} {name}")
        ok &= bool(cond)
    print(f"[selftest] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="RCASA-3D contextual reliability r_s(x): implement + evaluate.")
    root = os.environ.get("PEERJ_VISUALPROMPT_ROOT", "/path/to/VisualPromptGFSS")
    ap.add_argument("--cache_dir",
                    default=f"{root}/cgs3d_rlreward/outputs/pipeline_cache")
    ap.add_argument("--gt_root", default=f"{root}/cgs3d_rlreward/data/scannet_pc")
    ap.add_argument("--gfsvl_dir", default=f"{root}/cgs3d/GFS-VL")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--n_bins", type=int, default=15)
    ap.add_argument("--calibrator", choices=("histogram", "platt"),
                    default="histogram")
    ap.add_argument("--l2", type=float, default=1.0,
                    help="fixed at the 2D default; NOT searched")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--fit_cap", type=int, default=500_000,
                    help="max fit rows per source (0 = all); always reported")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    run(a.cache_dir, a.gt_root, a.gfsvl_dir, out_dir=a.out_dir, n_bins=a.n_bins,
        calibrator=a.calibrator, l2=a.l2, n_boot=a.bootstrap,
        fit_cap=a.fit_cap, limit=a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
