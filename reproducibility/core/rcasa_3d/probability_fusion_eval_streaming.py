"""Memory-bounded RCASA-3D probability-distribution fusion evaluator.

This module preserves the scientific protocol of probability_fusion_eval.py
while changing only data loading / fitting mechanics:

* successful scenes keep the same deterministic parity split
  (0,2,4,... FIT; 1,3,5,... EVAL);
* source calibrators and global informedness weights are fitted from the same
  complete fit rows as the original evaluator;
* contextual reliability is fitted ONCE from the exact same deterministic
  even-stride sample used by the original evaluator;
* evaluation loads one full d_prob scene at a time and retains only per-scene
  intersection/union statistics needed for official metrics/bootstrap.

The validated source-selection evaluator and the original
probability_fusion_eval.py remain untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from rcasa_core.calibration import HistogramCalibrator, PlattCalibrator
from rcasa_core.contextual import ContextualReliability, local_informedness
from rcasa_core.reliability import auroc, informedness
from rcasa_2d.evaluate_rcasa import paired_bootstrap
from rcasa_2d.regime_analysis import _json_safe, boot_ci
from .cache import N_CONCEPTS, load_class_space, load_scene, scene_paths
from .features import (
    FEATURE_NAMES,
    SOURCES,
    calibrated_probs,
    fit_mask,
    scene_features,
    source_correct,
)
from .regime_analysis import metrics_from_iu, predict, predict_oracle, scene_iu
from .contextual_eval import (
    PUBLISHED,
    BASELINE,
    ORACLE,
    predict_selection,
    switch_audit,
)
from .probability_fusion_eval import (
    PROB_VARIANTS,
    VARIANTS,
    load_scene_with_prob,
    predict_probability_fusion,
    print_report,
)


def _load_light(npz_path: str, gt_root: str) -> dict:
    """Load the ordinary RCASA scene without d_prob.

    The fit stages do not use the 200-way dense distribution, so keeping it out
    of those passes is the main memory saving.
    """
    sc = load_scene(npz_path, gt_root, want_votes=True)
    if sc is None:
        raise RuntimeError(
            f"scene became unavailable after pre-scan: {npz_path}"
        )
    return sc


def _scan_records(paths: Sequence[str], gt_root: str, verbose: bool = True):
    """Validate scenes one at a time and freeze the exact successful-scene order.

    This reproduces the original evaluator's important behaviour: parity is
    assigned *after* unaligned/skipped scenes are removed.  The probability
    diagnostics are also computed here while each full scene is resident, then
    the scene is immediately released.
    """
    records: List[dict] = []
    skipped: List[str] = []

    for j, p in enumerate(paths):
        sc = load_scene_with_prob(str(p), gt_root)
        if sc is None:
            skipped.append(str(p))
            continue
        records.append(
            dict(
                path=str(p),
                scene=str(sc["scene"]),
                d_prob_diag=dict(sc["d_prob_diag"]),
            )
        )
        del sc
        gc.collect()
        if verbose and (j + 1) % 25 == 0:
            print(f"[scan] checked {j + 1}/{len(paths)} cache files")

    if not records:
        raise SystemExit("no aligned scenes found")

    for i, rec in enumerate(records):
        rec["is_fit"] = (i % 2 == 0)

    return records, skipped


def _fit_calibration_streaming(
    fit_records: Sequence[dict],
    gt_root: str,
    n_bins: int,
    calibrator: str,
    verbose: bool = True,
):
    """Fit source calibration exactly as before, without retaining scenes.

    Calibration/global source reliability use all scalar confidence/correctness
    rows in the original evaluator, so we preserve that protocol.  Only the
    1-D scalar arrays are accumulated; no d_prob or full scene dictionaries are
    retained.
    """
    conf_f: Dict[str, List[np.ndarray]] = {s: [] for s in SOURCES}
    corr_f: Dict[str, List[np.ndarray]] = {s: [] for s in SOURCES}

    for j, rec in enumerate(fit_records):
        sc = _load_light(rec["path"], gt_root)
        corr = source_correct(sc)
        for s in SOURCES:
            m = fit_mask(sc, s)
            conf = sc["d_conf"] if s == "dense" else sc["s_conf"]
            conf_f[s].append(np.asarray(conf)[m])
            corr_f[s].append(np.asarray(corr[s])[m])
        del sc, corr
        gc.collect()
        if verbose and (j + 1) % 25 == 0:
            print(f"[fit/cal] streamed {j + 1}/{len(fit_records)} fit scenes")

    cal, cal_hist, weights, cal_report = {}, {}, {}, {}
    for s in SOURCES:
        cf = np.concatenate(conf_f[s]).astype(np.float64)
        rf = np.concatenate(corr_f[s]).astype(bool)

        # Match the original evaluator: both calibrator families are fitted,
        # then the requested one is selected; the histogram calibrator is also
        # retained as the frozen published anchor.
        cals = {
            "histogram": HistogramCalibrator(n_bins=n_bins).fit(cf, rf),
            "platt": PlattCalibrator().fit(cf, rf),
        }
        cal[s] = cals[calibrator]
        cal_hist[s] = cals["histogram"]
        a_fit = auroc(cf, rf)
        weights[s] = float(informedness(a_fit))
        cal_report[s] = dict(
            n_fit=int(cf.size),
            acc_fit=float(rf.mean()),
            auroc_fit=float(a_fit),
            w_s=float(weights[s]),
            calibrator=calibrator,
        )

        # Release this source's scalar fit rows before moving on.
        conf_f[s].clear()
        corr_f[s].clear()
        del cf, rf, cals
        gc.collect()

    del conf_f, corr_f
    gc.collect()
    return cal, cal_hist, weights, cal_report


def _count_context_rows(
    fit_records: Sequence[dict], gt_root: str, verbose: bool = True
) -> Dict[str, int]:
    """Count rows eligible for contextual fitting without constructing features."""
    totals = {s: 0 for s in SOURCES}
    for j, rec in enumerate(fit_records):
        sc = _load_light(rec["path"], gt_root)
        for s in SOURCES:
            totals[s] += int(np.count_nonzero(fit_mask(sc, s)))
        del sc
        gc.collect()
        if verbose and (j + 1) % 25 == 0:
            print(f"[fit/count] streamed {j + 1}/{len(fit_records)} fit scenes")
    return totals


def _even_stride_indices(total: int, fit_cap: int) -> np.ndarray:
    """Return exactly the indices used by the original evaluator."""
    if fit_cap > 0 and total > fit_cap:
        stride = total / float(fit_cap)
        return (np.arange(fit_cap) * stride).astype(np.int64)
    return np.arange(total, dtype=np.int64)


def _collect_context_samples(
    fit_records: Sequence[dict],
    gt_root: str,
    cal: dict,
    fit_rows: Dict[str, int],
    fit_cap: int,
    verbose: bool = True,
):
    """Collect the exact global even-stride contextual sample scene-by-scene.

    If the original evaluator conceptually concatenates all eligible rows as

        X = concat(scene_0, scene_2, ...)
        idx = floor(arange(cap) * len(X) / cap)
        X = X[idx]

    this routine selects those same global row indices while each scene is
    loaded, so the eventual ContextualReliability.fit() sees the same X/y once.
    """
    wanted = {s: _even_stride_indices(fit_rows[s], fit_cap) for s in SOURCES}
    offsets = {s: 0 for s in SOURCES}
    X_chunks: Dict[str, List[np.ndarray]] = {s: [] for s in SOURCES}
    y_chunks: Dict[str, List[np.ndarray]] = {s: [] for s in SOURCES}

    for j, rec in enumerate(fit_records):
        sc = _load_light(rec["path"], gt_root)
        feats, _ = scene_features(sc, cal)
        corr = source_correct(sc)

        for s in SOURCES:
            m = fit_mask(sc, s)
            pos = np.flatnonzero(m)
            n_local = int(pos.size)
            lo = offsets[s]
            hi = lo + n_local

            sel = wanted[s]
            a = int(np.searchsorted(sel, lo, side="left"))
            b = int(np.searchsorted(sel, hi, side="left"))
            if b > a:
                local_rank = sel[a:b] - lo
                point_idx = pos[local_rank]
                X_chunks[s].append(np.asarray(feats[s])[point_idx])
                y_chunks[s].append(np.asarray(corr[s])[point_idx])

            offsets[s] = hi

        del sc, feats, corr
        gc.collect()
        if verbose and (j + 1) % 25 == 0:
            print(f"[fit/context] streamed {j + 1}/{len(fit_records)} fit scenes")

    Xs, ys, fit_used = {}, {}, {}
    for s in SOURCES:
        if offsets[s] != fit_rows[s]:
            raise RuntimeError(
                f"{s}: streamed row count {offsets[s]} != expected {fit_rows[s]}"
            )
        if not X_chunks[s]:
            raise RuntimeError(f"{s}: no contextual fit rows collected")
        X = np.concatenate(X_chunks[s])
        y = np.concatenate(y_chunks[s]).astype(bool)
        expected = int(wanted[s].size)
        if X.shape[0] != expected or y.shape[0] != expected:
            raise RuntimeError(
                f"{s}: collected {X.shape[0]} rows, expected {expected}"
            )
        Xs[s], ys[s] = X, y
        fit_used[s] = expected

    return Xs, ys, fit_used


def run(
    cache_dir: str,
    gt_root: str,
    gfsvl_dir: str,
    out_dir: str = "",
    n_bins: int = 15,
    calibrator: str = "histogram",
    l2: float = 1.0,
    n_boot: int = 200,
    fit_cap: int = 500_000,
    limit: int = 0,
    chunk_size: int = 20_000,
    verbose: bool = True,
) -> dict:
    t_start = time.time()
    _, base_ids, novel_ids = load_class_space(gfsvl_dir)
    paths = scene_paths(cache_dir)
    if limit > 0:
        paths = paths[:limit]

    # ------------------------------------------------------------------
    # PASS 0: one-scene-at-a-time validation + exact successful-scene order.
    # ------------------------------------------------------------------
    records, skipped = _scan_records(paths, gt_root, verbose=verbose)
    fit_records = [r for r in records if r["is_fit"]]
    eval_records = [r for r in records if not r["is_fit"]]

    if verbose:
        print(
            f"[stream] {len(records)} aligned scenes "
            f"({len(fit_records)} fit / {len(eval_records)} eval); "
            f"retaining no full-scene collection"
        )

    # ------------------------------------------------------------------
    # PASS 1: source calibration / global reliability from all fit rows.
    # ------------------------------------------------------------------
    cal, cal_hist, weights, cal_report = _fit_calibration_streaming(
        fit_records,
        gt_root,
        n_bins=n_bins,
        calibrator=calibrator,
        verbose=verbose,
    )

    # ------------------------------------------------------------------
    # PASS 2A: count contextual-fit rows; no feature matrices retained.
    # PASS 2B: collect exact deterministic even-stride sample, then fit ONCE.
    # ------------------------------------------------------------------
    fit_rows = _count_context_rows(fit_records, gt_root, verbose=verbose)
    Xs, ys, fit_used = _collect_context_samples(
        fit_records,
        gt_root,
        cal,
        fit_rows=fit_rows,
        fit_cap=fit_cap,
        verbose=verbose,
    )

    ctx = ContextualReliability(SOURCES, FEATURE_NAMES, l2=l2).fit(Xs, ys)
    del Xs, ys
    gc.collect()

    if verbose:
        for s in SOURCES:
            if fit_used[s] < fit_rows[s]:
                print(
                    f"[fit] {s}: {fit_used[s]:,} of {fit_rows[s]:,} rows used "
                    "(deterministic even stride)"
                )
            else:
                print(f"[fit] {s}: {fit_used[s]:,} rows used")

    # ------------------------------------------------------------------
    # PASS 3: one full evaluation scene at a time.  Only I/U + audits persist.
    # ------------------------------------------------------------------
    acc = {
        v: [np.zeros(N_CONCEPTS, np.int64), np.zeros(N_CONCEPTS, np.int64)]
        for v in VARIANTS
    }
    per_scene = {v: [] for v in VARIANTS}
    audits = {
        v: dict(n_valid=0, n_switch=0, beneficial=0, harmful=0, neutral=0)
        for v in VARIANTS
    }
    gate_ok = gate_n = 0

    for j, rec in enumerate(eval_records):
        sc = load_scene_with_prob(rec["path"], gt_root)
        if sc is None:
            raise RuntimeError(
                f"evaluation scene became unavailable after pre-scan: {rec['path']}"
            )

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
                gate_ok += int(
                    np.array_equal(pred, predict("rcasa", sc, cal_hist))
                )
            elif v == BASELINE:
                pred = predict_selection(BASELINE, sc, p_hat, weights, r)
            elif v == "rcasa_ctx_select":
                pred = predict_selection("rcasa_ctx", sc, p_hat, weights, r)
            elif v in PROB_VARIANTS:
                pred = predict_probability_fusion(
                    v, sc, p_hat, weights, r, chunk_size=chunk_size
                )
            elif v == ORACLE:
                pred = predict_oracle(v, sc)
            else:
                raise ValueError(v)

            i_, u_ = scene_iu(pred, sc["gt"], sc["valid"])
            acc[v][0] += i_
            acc[v][1] += u_
            per_scene[v].append(
                (
                    sc["scene"],
                    False,
                    i_.astype(np.float64),
                    u_.astype(np.float64),
                )
            )
            a = switch_audit(pred, sc)
            for k in audits[v]:
                audits[v][k] += a[k]
            del pred, i_, u_, a

        del sc, feats, p_hat, p_hat_pub, p_ctx, r
        gc.collect()
        if verbose:
            print(
                f"[eval] {j + 1}/{len(eval_records)} "
                f"{rec['scene']} complete"
            )

    official = {
        v: metrics_from_iu(acc[v][0], acc[v][1], base_ids, novel_ids)
        for v in VARIANTS
    }
    for v in VARIANTS:
        au = audits[v]
        official[v]["switch_rate"] = au["n_switch"] / max(au["n_valid"], 1)
        official[v]["beneficial"] = au["beneficial"]
        official[v]["harmful"] = au["harmful"]
        official[v]["neutral"] = au["neutral"]
        official[v]["net_switch_gain"] = au["beneficial"] - au["harmful"]
        official[v]["precision_of_switches"] = au["beneficial"] / max(
            au["n_switch"], 1
        )

    boot = paired_bootstrap(
        per_scene,
        VARIANTS,
        base_ids,
        novel_ids,
        n_boot=n_boot,
        scope="all",
        ref=PUBLISHED,
    )
    hm = {v: official[v]["HM"] * 100.0 for v in VARIANTS}

    diag = [r["d_prob_diag"] for r in records]
    cache_diag = dict(
        mean_mass=float(np.mean([d["mean_mass"] for d in diag])),
        min_mass=float(np.min([d["min_mass"] for d in diag])),
        max_mass=float(np.max([d["max_mass"] for d in diag])),
        mean_argmax_agree=float(np.mean([d["argmax_agree"] for d in diag])),
    )

    comparisons = {}
    for v in ("rcasa_ctx_select", *PROB_VARIANTS):
        lo, hi = boot_ci(boot, v)
        comparisons[v] = dict(
            hm=hm[v],
            gain_vs_published=hm[v] - hm[PUBLISHED],
            ci_vs_published=[lo, hi],
        )
    comparisons["prob_ctx_vs_rcasa_ctx_select"] = dict(
        gain_hm=hm["prob_ctx"] - hm["rcasa_ctx_select"]
    )

    res = dict(
        official=official,
        hm=hm,
        calibration=cal_report,
        weights=weights,
        bootstrap=boot,
        comparisons=comparisons,
        gate=dict(n=gate_n, ok=gate_ok, passed=bool(gate_n == gate_ok)),
        cache_probability_diagnostics=cache_diag,
        meta=dict(
            cache_dir=str(cache_dir),
            n_scenes=len(records),
            n_fit=len(fit_records),
            n_eval=len(eval_records),
            eval_scenes=[r["scene"] for r in eval_records],
            skipped=skipped,
            l2=l2,
            calibrator=calibrator,
            fit_cap=fit_cap,
            fit_rows=fit_rows,
            fit_used=fit_used,
            n_boot=n_boot,
            chunk_size=chunk_size,
            streaming=True,
            runtime_s=float(time.time() - t_start),
        ),
    )

    print_report(res)
    if out_dir:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        fp = p / "rcasa_3d_probability_fusion.json"
        fp.write_text(json.dumps(_json_safe(res), indent=2))
        print(f"\n[json] {fp}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="RCASA-3D probability-fusion evaluator (streaming, memory bounded)."
    )
    root = os.environ.get("PEERJ_VISUALPROMPT_ROOT", "/path/to/VisualPromptGFSS")
    ap.add_argument(
        "--cache_dir",
        default=f"{root}/rcasa/experiments/scannet200_full/pipeline_cache",
    )
    ap.add_argument("--gt_root", default=f"{root}/cgs3d/GFS-VL/data/ScanNet200")
    ap.add_argument("--gfsvl_dir", default=f"{root}/cgs3d/GFS-VL")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--n_bins", type=int, default=15)
    ap.add_argument(
        "--calibrator", choices=("histogram", "platt"), default="histogram"
    )
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--fit_cap", type=int, default=500_000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk_size", type=int, default=20_000)
    a = ap.parse_args(argv)

    run(
        a.cache_dir,
        a.gt_root,
        a.gfsvl_dir,
        out_dir=a.out_dir,
        n_bins=a.n_bins,
        calibrator=a.calibrator,
        l2=a.l2,
        n_boot=a.bootstrap,
        fit_cap=a.fit_cap,
        limit=a.limit,
        chunk_size=a.chunk_size,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())


