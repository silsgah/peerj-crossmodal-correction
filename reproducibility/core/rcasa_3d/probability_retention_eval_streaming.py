"""Matched semantic-retention controls for RCASA-3D.

Question:
    Does retaining non-argmax class probability mass before fusion explain
    the gain of distribution-preserving arbitration?

All controls use:
    - the same successful-scene order and FIT/EVAL parity split as the
      validated streaming evaluator;
    - the same frozen dense RegionPLC distribution;
    - the same sparse SAM3 cross-view evidence;
    - the same 0.5 / 0.5 fusion where sparse evidence exists;
    - dense-only prediction where sparse evidence is absent.

Only the amount of semantic support retained BEFORE fusion changes.

Ladder:
    onehot_avg   = top-1 / argmax-only semantic evidence
    top2_avg
    top5_avg
    top10_avg
    top20_avg
    prob_avg     = all semantic probability mass retained

The validated probability_fusion_eval_streaming.py remains untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

from rcasa_2d.evaluate_rcasa import paired_bootstrap
from rcasa_2d.regime_analysis import _json_safe, boot_ci

from .cache import N_CONCEPTS, load_class_space, scene_paths
from .features import calibrated_probs
from .regime_analysis import metrics_from_iu, predict, scene_iu
from .contextual_eval import PUBLISHED, predict_selection, switch_audit

from .probability_fusion_eval import (
    load_scene_with_prob,
    predict_probability_fusion,
    _sparse_prepare,
)

from .probability_fusion_eval_streaming import (
    _scan_records,
    _fit_calibration_streaming,
)


RETENTION = {
    "onehot_avg": 1,
    "top2_avg": 2,
    "top5_avg": 5,
    "top10_avg": 10,
    "top20_avg": 20,
}

VARIANTS = (
    "dense_only",
    PUBLISHED,
    *RETENTION.keys(),
    "prob_avg",
)


def _retain_topk(p: np.ndarray, k: int) -> np.ndarray:
    """Keep top-k entries of each row and renormalise.

    Zero-mass rows remain zero.
    """
    p = np.asarray(p, dtype=np.float32)

    if k >= p.shape[1]:
        return p.copy()

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    idx = np.argpartition(p, -k, axis=1)[:, -k:]

    out = np.zeros_like(p, dtype=np.float32)
    rows = np.arange(p.shape[0])[:, None]
    out[rows, idx] = p[rows, idx]

    mass = out.sum(axis=1, keepdims=True)
    nz = mass[:, 0] > 0.0
    out[nz] /= mass[nz]

    return out


def predict_retention_avg(
    sc: dict,
    k: int | None,
    chunk_size: int = 5000,
) -> np.ndarray:
    """Matched 0.5/0.5 fusion after top-k semantic retention.

    k=None means all probability mass is retained.

    Sparse evidence is reconstructed from the exact cached COO evidence and
    normalised per point identically to probability_fusion_eval.py.
    """
    d_prob = np.asarray(sc["d_prob"], dtype=np.float32)
    n = int(sc["n_points"])

    pt, cc, sv, _, has_s = _sparse_prepare(sc)

    out = np.empty(n, dtype=np.int64)

    for lo in range(0, n, chunk_size):
        hi = min(lo + chunk_size, n)
        m = hi - lo

        # Dense semantic distribution.
        d = d_prob[lo:hi]
        if k is not None:
            d = _retain_topk(d, k)
        else:
            d = d.copy()

        # Sparse semantic distribution, dense only within this small chunk.
        s = np.zeros((m, N_CONCEPTS), dtype=np.float32)

        a = np.searchsorted(pt, lo, side="left")
        b = np.searchsorted(pt, hi, side="left")

        if b > a:
            p_local = pt[a:b] - lo
            c_local = cc[a:b]

            # sv is already per-point normalised by _sparse_prepare.
            np.add.at(s, (p_local, c_local), sv[a:b])

        if k is not None:
            s = _retain_topk(s, k)

        h = has_s[lo:hi]

        # Exact matched fusion:
        # no sparse evidence -> dense only
        # sparse evidence    -> 0.5 dense + 0.5 sparse
        fused = d
        if np.any(h):
            fused[h] = 0.5 * d[h] + 0.5 * s[h]

        out[lo:hi] = fused.argmax(axis=1)

    return out


def _pair_counts(pred: np.ndarray, ref: np.ndarray, sc: dict) -> dict:
    """Point-level correction/harm counts relative to a reference."""
    valid = np.asarray(sc["valid"], dtype=bool)
    gt = np.asarray(sc["gt"])

    p_ok = np.asarray(pred) == gt
    r_ok = np.asarray(ref) == gt

    beneficial = int(np.count_nonzero(valid & p_ok & ~r_ok))
    harmful = int(np.count_nonzero(valid & ~p_ok & r_ok))
    same_correct = int(np.count_nonzero(valid & p_ok & r_ok))
    same_wrong = int(np.count_nonzero(valid & ~p_ok & ~r_ok))

    return dict(
        beneficial=beneficial,
        harmful=harmful,
        net=beneficial - harmful,
        same_correct=same_correct,
        same_wrong=same_wrong,
    )


def _scene_metric_dict(i_, u_, base_ids, novel_ids) -> dict:
    m = metrics_from_iu(i_, u_, base_ids, novel_ids)
    return dict(
        base_mIoU=100.0 * float(m["base_mIoU"]),
        novel_mIoU=100.0 * float(m["novel_mIoU"]),
        HM=100.0 * float(m["HM"]),
        n_base_present=int(np.count_nonzero(u_[np.asarray(base_ids)] > 0)),
        n_novel_present=int(np.count_nonzero(u_[np.asarray(novel_ids)] > 0)),
    )


def run(
    cache_dir: str,
    gt_root: str,
    gfsvl_dir: str,
    out_dir: str = "",
    n_bins: int = 15,
    calibrator: str = "histogram",
    n_boot: int = 2000,
    limit: int = 0,
    chunk_size: int = 5000,
    verbose: bool = True,
):
    t0 = time.time()

    _, base_ids, novel_ids = load_class_space(gfsvl_dir)

    paths = scene_paths(cache_dir)
    if limit > 0:
        paths = paths[:limit]

    # Exact same successful-scene order and parity split as validated evaluator.
    records, skipped = _scan_records(paths, gt_root, verbose=verbose)
    fit_records = [r for r in records if r["is_fit"]]
    eval_records = [r for r in records if not r["is_fit"]]

    print(
        f"[retention] {len(records)} aligned scenes "
        f"({len(fit_records)} fit / {len(eval_records)} eval)"
    )

    # Only needed to reproduce the frozen published hard RCASA anchor.
    _, cal_hist, weights, cal_report = _fit_calibration_streaming(
        fit_records,
        gt_root,
        n_bins=n_bins,
        calibrator=calibrator,
        verbose=verbose,
    )

    acc = {
        v: [
            np.zeros(N_CONCEPTS, dtype=np.int64),
            np.zeros(N_CONCEPTS, dtype=np.int64),
        ]
        for v in VARIANTS
    }

    per_scene = {v: [] for v in VARIANTS}
    audits = {
        v: dict(
            n_valid=0,
            n_switch=0,
            beneficial=0,
            harmful=0,
            neutral=0,
        )
        for v in VARIANTS
    }

    scene_rows = []

    published_gate_n = 0
    published_gate_ok = 0

    # Critical implementation identity:
    # our all-mass implementation must equal the already validated prob_avg.
    all_gate_n = 0
    all_gate_ok = 0

    for j, rec in enumerate(eval_records):
        sc = load_scene_with_prob(rec["path"], gt_root)
        if sc is None:
            raise RuntimeError(
                f"evaluation scene unavailable after pre-scan: {rec['path']}"
            )

        p_hat_pub = calibrated_probs(sc, cal_hist)

        pred = {}

        pred["dense_only"] = np.asarray(sc["d_hyp"]).copy()

        pred[PUBLISHED] = predict_selection(
            PUBLISHED,
            sc,
            p_hat_pub,
            weights,
            None,
        )

        published_gate_n += 1
        published_gate_ok += int(
            np.array_equal(
                pred[PUBLISHED],
                predict("rcasa", sc, cal_hist),
            )
        )

        for name, k in RETENTION.items():
            pred[name] = predict_retention_avg(
                sc,
                k=k,
                chunk_size=chunk_size,
            )

        # Existing validated full-distribution implementation.
        pred["prob_avg"] = predict_probability_fusion(
            "prob_avg",
            sc,
            None,
            None,
            None,
            chunk_size=chunk_size,
        )

        # Independent all-mass implementation must reproduce prob_avg exactly.
        pred_all_check = predict_retention_avg(
            sc,
            k=None,
            chunk_size=chunk_size,
        )
        all_gate_n += 1
        all_gate_ok += int(
            np.array_equal(pred_all_check, pred["prob_avg"])
        )
        del pred_all_check

        row = dict(
            scene=str(sc["scene"]),
            n_points=int(sc["n_points"]),
            n_valid=int(np.count_nonzero(sc["valid"])),
            methods={},
        )

        scene_iu_cache = {}

        for v in VARIANTS:
            i_, u_ = scene_iu(pred[v], sc["gt"], sc["valid"])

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

            scene_iu_cache[v] = (i_, u_)
            row["methods"][v] = _scene_metric_dict(
                i_,
                u_,
                base_ids,
                novel_ids,
            )

            a = switch_audit(pred[v], sc)
            for key in audits[v]:
                audits[v][key] += a[key]

        # Point-level mechanism counts for later qualitative selection.
        row["prob_avg_vs_published"] = _pair_counts(
            pred["prob_avg"],
            pred[PUBLISHED],
            sc,
        )

        row["prob_avg_vs_onehot"] = _pair_counts(
            pred["prob_avg"],
            pred["onehot_avg"],
            sc,
        )

        # Convenient deterministic scene deltas.
        row["delta_HM_probavg_vs_published"] = (
            row["methods"]["prob_avg"]["HM"]
            - row["methods"][PUBLISHED]["HM"]
        )
        row["delta_HM_probavg_vs_onehot"] = (
            row["methods"]["prob_avg"]["HM"]
            - row["methods"]["onehot_avg"]["HM"]
        )
        row["delta_novel_probavg_vs_published"] = (
            row["methods"]["prob_avg"]["novel_mIoU"]
            - row["methods"][PUBLISHED]["novel_mIoU"]
        )
        row["delta_novel_probavg_vs_onehot"] = (
            row["methods"]["prob_avg"]["novel_mIoU"]
            - row["methods"]["onehot_avg"]["novel_mIoU"]
        )

        scene_rows.append(row)

        del sc, pred, scene_iu_cache
        gc.collect()

        if verbose:
            print(
                f"[eval] {j+1}/{len(eval_records)} "
                f"{rec['scene']} complete"
            )

    official = {
        v: metrics_from_iu(
            acc[v][0],
            acc[v][1],
            base_ids,
            novel_ids,
        )
        for v in VARIANTS
    }

    for v in VARIANTS:
        au = audits[v]
        official[v]["switch_rate"] = (
            au["n_switch"] / max(au["n_valid"], 1)
        )
        official[v]["beneficial"] = au["beneficial"]
        official[v]["harmful"] = au["harmful"]
        official[v]["neutral"] = au["neutral"]
        official[v]["net_switch_gain"] = (
            au["beneficial"] - au["harmful"]
        )
        official[v]["precision_of_switches"] = (
            au["beneficial"] / max(au["n_switch"], 1)
        )

    hm = {
        v: 100.0 * official[v]["HM"]
        for v in VARIANTS
    }

    # Bootstrap against published hard RCASA.
    boot_pub = paired_bootstrap(
        per_scene,
        VARIANTS,
        base_ids,
        novel_ids,
        n_boot=n_boot,
        scope="all",
        ref=PUBLISHED,
    )

    # More important mechanistic bootstrap:
    # every retention variant directly against top-1 / onehot collapse.
    boot_onehot = paired_bootstrap(
        per_scene,
        VARIANTS,
        base_ids,
        novel_ids,
        n_boot=n_boot,
        scope="all",
        ref="onehot_avg",
    )

    comparisons = {}

    for v in VARIANTS:
        lo_pub, hi_pub = boot_ci(boot_pub, v)
        lo_1h, hi_1h = boot_ci(boot_onehot, v)

        comparisons[v] = dict(
            HM=hm[v],
            gain_vs_published=hm[v] - hm[PUBLISHED],
            ci_vs_published=[lo_pub, hi_pub],
            gain_vs_onehot=hm[v] - hm["onehot_avg"],
            ci_vs_onehot=[lo_1h, hi_1h],
        )

    res = dict(
        official=official,
        hm=hm,
        calibration=cal_report,
        comparisons=comparisons,
        bootstrap_vs_published=boot_pub,
        bootstrap_vs_onehot=boot_onehot,
        gates=dict(
            published_identity=dict(
                n=published_gate_n,
                ok=published_gate_ok,
                passed=bool(
                    published_gate_n == published_gate_ok
                ),
            ),
            full_distribution_identity=dict(
                n=all_gate_n,
                ok=all_gate_ok,
                passed=bool(all_gate_n == all_gate_ok),
            ),
        ),
        per_scene=scene_rows,
        meta=dict(
            cache_dir=str(cache_dir),
            n_scenes=len(records),
            n_fit=len(fit_records),
            n_eval=len(eval_records),
            eval_scenes=[r["scene"] for r in eval_records],
            skipped=skipped,
            retention_k=dict(RETENTION),
            n_boot=n_boot,
            chunk_size=chunk_size,
            runtime_s=float(time.time() - t0),
        ),
    )

    print("=" * 112)
    print("RCASA-3D — matched semantic-retention ablation")
    print("=" * 112)
    print(
        f"scenes: {len(records)} "
        f"({len(fit_records)} fit / {len(eval_records)} eval)"
    )
    print(
        "[gate] published identity: "
        f"{published_gate_ok}/{published_gate_n} "
        f"({'PASS' if published_gate_ok == published_gate_n else 'FAIL'})"
    )
    print(
        "[gate] all-retention == validated prob_avg: "
        f"{all_gate_ok}/{all_gate_n} "
        f"({'PASS' if all_gate_ok == all_gate_n else 'FAIL'})"
    )
    print("-" * 112)
    print(
        f"{'rule':<20}"
        f"{'Base':>9}"
        f"{'Novel':>9}"
        f"{'HM':>9}"
        f"{'dHM(pub)':>11}"
        f"{'dHM(1hot)':>12}"
        f"{'95% CI vs 1hot':>22}"
    )

    for v in VARIANTS:
        o = official[v]
        lo, hi = boot_ci(boot_onehot, v)
        ci = (
            ""
            if v == "onehot_avg" or lo is None
            else f"[{lo:+.2f},{hi:+.2f}]"
        )

        print(
            f"{v:<20}"
            f"{100*o['base_mIoU']:>9.2f}"
            f"{100*o['novel_mIoU']:>9.2f}"
            f"{100*o['HM']:>9.2f}"
            f"{hm[v]-hm[PUBLISHED]:>+11.2f}"
            f"{hm[v]-hm['onehot_avg']:>+12.2f}"
            f"{ci:>22}"
        )

    print("=" * 112)

    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        fp = out / "rcasa_3d_probability_retention.json"
        fp.write_text(
            json.dumps(_json_safe(res), indent=2)
        )
        print(f"[json] {fp}")

    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Matched top-k semantic-retention evaluator "
            "for RCASA-3D."
        )
    )

    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--gt_root", required=True)
    ap.add_argument("--gfsvl_dir", required=True)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--n_bins", type=int, default=15)
    ap.add_argument(
        "--calibrator",
        choices=("histogram", "platt"),
        default="histogram",
    )
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk_size", type=int, default=5000)

    a = ap.parse_args(argv)

    run(
        cache_dir=a.cache_dir,
        gt_root=a.gt_root,
        gfsvl_dir=a.gfsvl_dir,
        out_dir=a.out_dir,
        n_bins=a.n_bins,
        calibrator=a.calibrator,
        n_boot=a.bootstrap,
        limit=a.limit,
        chunk_size=a.chunk_size,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
