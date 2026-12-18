"""
J2: Cross-view agreement as a reliability signal for semantic correction.

This analysis uses EXACTLY the same lifted GroundingDINO+SAM2.1 evidence,
RegionPLC predictions, class space, geometry, and five scenes as the J1
cross-view verification diagnostic.

No model inference is performed and no existing artifact is modified.

Primary question
----------------
Among points where the sparse branch proposes a novel-class correction,
does increasing cross-view agreement correspond to safer semantic correction?

For each agreement bin, evaluated candidate points are partitioned into:

    FIX:
        dense wrong, sparse proposal correct

    DAMAGE:
        dense correct, sparse proposal wrong

    BOTH_CORRECT:
        dense correct, sparse proposal correct

    BOTH_WRONG:
        dense wrong, sparse proposal wrong

Proposal precision, fix rate, damage rate, and net beneficial correction rate
are reported. Rates use all evaluated candidate corrections in the bin as
their denominator.

Important
---------
Agreement is descriptive here. The bins are NOT used to select a new
operating threshold. The pre-specified tau=.50 comparison remains unchanged.
"""

from pathlib import Path
import json
import os
import sys
import time

import numpy as np

# -------------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------------

EXPERIMENT_ROOT = Path(os.environ.get("PEERJ_EXPERIMENT_ROOT", "/path/to/experiment-root"))
RL = Path(os.environ.get("PEERJ_RL_ROOT", str(EXPERIMENT_ROOT / "3D-RL")))
VISUAL = Path(os.environ.get("PEERJ_VISUALPROMPT_ROOT", str(EXPERIMENT_ROOT / "VisualPromptGFSS")))

CACHE_ROOT = RL / "outputs/pipeline_cache_prob_full312"
GT_ROOT = os.environ.get("PEERJ_SCANNET200_ROOT", str(EXPERIMENT_ROOT / "datasets/GFS_PCS/ScanNet200"))
GFSVL = VISUAL / "GFS-VL"
SCENE_FILE = RL / "gsam2_source_indep5_scenes.txt"

OUT_DIR = RL / "journal_ivc/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Import J1 itself so J2 cannot silently diverge from J1's lifting rule.
JOURNAL_DIR = RL / "journal_ivc"
if str(JOURNAL_DIR) not in sys.path:
    sys.path.insert(0, str(JOURNAL_DIR))

from eval_gsam2_consensus5 import (  # noqa: E402
    lift_gsam2_hard,
    metric_dict,
)

from rcasa_3d.probability_fusion_eval import load_scene_with_prob  # noqa: E402
from rcasa_3d.cache import load_class_space  # noqa: E402
from rcasa_3d.regime_analysis import scene_iu  # noqa: E402


# -------------------------------------------------------------------------
# Fixed analysis definition
# -------------------------------------------------------------------------

# Intervals:
#   (0,.2], (.2,.4], (.4,.6], (.6,.8], (.8,1]
#
# np.digitize with right=True and edges below gives exactly these intervals
# for strictly positive candidate scores.
BIN_EDGES = np.asarray(
    [0.0, 0.20, 0.40, 0.60, 0.80, 1.00],
    dtype=np.float64,
)

BIN_LABELS = [
    "(0,.2]",
    "(.2,.4]",
    "(.4,.6]",
    "(.6,.8]",
    "(.8,1]",
]

PRIMARY_TAU = 0.50

# Exact J1 checksums from the completed five-scene diagnostic.
EXPECTED_SCENES = 5
EXPECTED_TOTAL_POINTS = 906_017
EXPECTED_ALL_CANDIDATES = 197_747

EXPECTED_DIRECT = {
    "base": 29.44,
    "novel": 12.78,
    "hm": 17.82,
}

EXPECTED_TAU50 = {
    "base": 30.25,
    "novel": 13.68,
    "hm": 18.84,
}

# J1 printed values are rounded to two decimals. Allow only rounding-scale
# tolerance when reproducing those headline metrics.
METRIC_TOL = 0.015


def fail(msg):
    raise RuntimeError(msg)


def check_close(name, value, expected, tol=METRIC_TOL):
    if not np.isfinite(value):
        fail(f"{name}: non-finite value {value}")

    if abs(float(value) - float(expected)) > tol:
        fail(
            f"{name}: reconstructed value {value:.6f} does not "
            f"match J1 printed value {expected:.2f} within tolerance {tol}"
        )


def add_iu(dst_i, dst_u, src_i, src_u):
    if dst_i is None:
        return (
            np.asarray(src_i, dtype=np.float64).copy(),
            np.asarray(src_u, dtype=np.float64).copy(),
        )

    if dst_i.shape != np.asarray(src_i).shape:
        fail(
            f"Intersection shape changed: {dst_i.shape} "
            f"vs {np.asarray(src_i).shape}"
        )

    if dst_u.shape != np.asarray(src_u).shape:
        fail(
            f"Union shape changed: {dst_u.shape} "
            f"vs {np.asarray(src_u).shape}"
        )

    dst_i += src_i
    dst_u += src_u
    return dst_i, dst_u


def empty_counts():
    return {
        "n": 0,
        "fix": 0,
        "damage": 0,
        "both_correct": 0,
        "both_wrong": 0,
        "dense_correct": 0,
        "sparse_correct": 0,
        "gt_base": 0,
        "gt_novel": 0,
        "gt_other": 0,
    }


def update_counts(counts, dense, sparse, gt, base_mask, novel_mask):
    n = int(gt.size)

    dense_correct = dense == gt
    sparse_correct = sparse == gt

    fix = (~dense_correct) & sparse_correct
    damage = dense_correct & (~sparse_correct)
    both_correct = dense_correct & sparse_correct
    both_wrong = (~dense_correct) & (~sparse_correct)

    # Logical partition must be exhaustive and mutually exclusive.
    partition_sum = (
        fix.astype(np.int8)
        + damage.astype(np.int8)
        + both_correct.astype(np.int8)
        + both_wrong.astype(np.int8)
    )

    if n and not np.all(partition_sum == 1):
        fail("Correction outcome partition is not mutually exclusive/exhaustive")

    # With a single GT label, if both predictions are correct they must agree.
    if np.any(both_correct & (dense != sparse)):
        fail(
            "Found BOTH_CORRECT point where dense and sparse labels differ; "
            "possible class-index mismatch"
        )

    counts["n"] += n
    counts["fix"] += int(np.sum(fix))
    counts["damage"] += int(np.sum(damage))
    counts["both_correct"] += int(np.sum(both_correct))
    counts["both_wrong"] += int(np.sum(both_wrong))
    counts["dense_correct"] += int(np.sum(dense_correct))
    counts["sparse_correct"] += int(np.sum(sparse_correct))
    counts["gt_base"] += int(np.sum(base_mask))
    counts["gt_novel"] += int(np.sum(novel_mask))
    counts["gt_other"] += int(
        n - np.sum(base_mask) - np.sum(novel_mask)
    )


def finalize_counts(counts):
    n = counts["n"]

    if (
        counts["fix"]
        + counts["damage"]
        + counts["both_correct"]
        + counts["both_wrong"]
        != n
    ):
        fail("Final outcome counts do not sum to candidate count")

    if counts["dense_correct"] != (
        counts["damage"] + counts["both_correct"]
    ):
        fail("Dense-correct checksum failed")

    if counts["sparse_correct"] != (
        counts["fix"] + counts["both_correct"]
    ):
        fail("Sparse-correct checksum failed")

    def rate(x):
        return float(x / n) if n else None

    return {
        **{k: int(v) for k, v in counts.items()},
        "proposal_precision": rate(counts["sparse_correct"]),
        "dense_accuracy_before": rate(counts["dense_correct"]),
        "fix_rate": rate(counts["fix"]),
        "damage_rate": rate(counts["damage"]),
        "net_rate": (
            rate(counts["fix"] - counts["damage"])
            if n
            else None
        ),
        "both_correct_rate": rate(counts["both_correct"]),
        "both_wrong_rate": rate(counts["both_wrong"]),
        "gt_base_fraction": rate(counts["gt_base"]),
        "gt_novel_fraction": rate(counts["gt_novel"]),
        "gt_other_fraction": rate(counts["gt_other"]),
    }


def class_membership(labels, class_ids):
    return np.isin(
        labels,
        np.asarray(class_ids, dtype=np.int64),
        assume_unique=False,
    )


def main():
    start = time.time()

    print("=" * 88)
    print("J2 — CROSS-VIEW AGREEMENT AS CORRECTION RELIABILITY")
    print("=" * 88)
    print("Evidence       : existing GroundingDINO + SAM2.1 hard semantic masks")
    print("Dense prior    : frozen RegionPLC")
    print("Projection     : imported directly from successful J1 evaluator")
    print("Model inference: NONE")
    print("Existing files : READ ONLY")
    print("Threshold use  : descriptive bins only; no threshold selection")
    print("=" * 88)

    if not SCENE_FILE.is_file():
        fail(f"Missing scene file: {SCENE_FILE}")

    scenes = [
        x.strip()
        for x in SCENE_FILE.read_text().splitlines()
        if x.strip()
    ]

    if len(scenes) != EXPECTED_SCENES:
        fail(
            f"Expected {EXPECTED_SCENES} scenes, found {len(scenes)}: "
            f"{scenes}"
        )

    if len(set(scenes)) != len(scenes):
        fail(f"Duplicate scene IDs in {SCENE_FILE}")

    _, base_ids, novel_ids = load_class_space(GFSVL)

    base_ids = np.asarray(base_ids, dtype=np.int64)
    novel_ids = np.asarray(novel_ids, dtype=np.int64)

    if base_ids.size != 12:
        fail(f"Expected 12 base classes, found {base_ids.size}")

    if novel_ids.size != 45:
        fail(f"Expected 45 novel classes, found {novel_ids.size}")

    if np.intersect1d(base_ids, novel_ids).size:
        fail("Base and novel class IDs overlap")

    if np.any(base_ids < 0) or np.any(base_ids >= 200):
        fail("Base IDs fall outside canonical 200-way space")

    if np.any(novel_ids < 0) or np.any(novel_ids >= 200):
        fail("Novel IDs fall outside canonical 200-way space")

    # Aggregate metric reconstructions.
    direct_i = direct_u = None
    tau50_i = tau50_u = None

    total_points = 0
    all_candidate_count = 0
    evaluated_point_count = 0
    evaluated_candidate_count = 0

    global_bins = [empty_counts() for _ in BIN_LABELS]
    scene_rows = []

    for scene_idx, scene in enumerate(scenes, start=1):
        print(f"\n[{scene_idx}/{len(scenes)}] {scene}")

        cache_file = CACHE_ROOT / f"{scene}.npz"

        if not cache_file.is_file():
            fail(f"{scene}: missing RegionPLC cache {cache_file}")

        sc = load_scene_with_prob(
            cache_file,
            GT_ROOT,
        )

        coord = np.asarray(sc["coord"])
        dense = np.asarray(sc["d_hyp"], dtype=np.int64)
        gt = np.asarray(sc["gt"], dtype=np.int64)
        valid_gt = np.asarray(sc["valid"], dtype=bool)

        n_points = int(coord.shape[0])

        if dense.shape != (n_points,):
            fail(
                f"{scene}: dense shape {dense.shape} != ({n_points},)"
            )

        if gt.shape != (n_points,):
            fail(
                f"{scene}: GT shape {gt.shape} != ({n_points},)"
            )

        if valid_gt.shape != (n_points,):
            fail(
                f"{scene}: valid shape {valid_gt.shape} != ({n_points},)"
            )

        if not np.isfinite(coord).all():
            fail(f"{scene}: non-finite point coordinates")

        best_score, best_class, seen, n_frames = lift_gsam2_hard(
            scene,
            coord,
            novel_ids,
        )

        best_score = np.asarray(best_score, dtype=np.float64)
        best_class = np.asarray(best_class, dtype=np.int64)
        seen = np.asarray(seen, dtype=np.float64)

        if n_frames != 10:
            fail(
                f"{scene}: J1 lifting processed {n_frames} frames, expected 10"
            )

        for name, arr in [
            ("best_score", best_score),
            ("best_class", best_class),
            ("seen", seen),
        ]:
            if arr.shape != (n_points,):
                fail(
                    f"{scene}: {name} shape {arr.shape} != ({n_points},)"
                )

        if not np.isfinite(best_score).all():
            fail(f"{scene}: non-finite agreement score")

        if not np.isfinite(seen).all():
            fail(f"{scene}: non-finite seen count")

        if np.any(best_score < -1e-7) or np.any(best_score > 1.0 + 1e-7):
            fail(
                f"{scene}: agreement outside [0,1]: "
                f"min={best_score.min()}, max={best_score.max()}"
            )

        if np.any(seen < 0):
            fail(f"{scene}: negative visibility count")

        has_candidate = (
            (best_score > 0.0)
            & (best_class >= 0)
        )

        if np.any(has_candidate & (seen <= 0)):
            fail(f"{scene}: candidate exists with zero visible views")

        if np.any(
            has_candidate
            & (~class_membership(best_class, novel_ids))
        ):
            bad = np.unique(
                best_class[
                    has_candidate
                    & (~class_membership(best_class, novel_ids))
                ]
            )
            fail(
                f"{scene}: sparse proposal outside novel class set: {bad}"
            )

        if np.any((~has_candidate) & (best_class >= 0)):
            fail(
                f"{scene}: non-candidate point has non-negative best_class"
            )

        # -----------------------------------------------------------------
        # Reconstruct J1 predictions exactly.
        # -----------------------------------------------------------------

        direct_pred = dense.copy()
        direct_pred[has_candidate] = best_class[has_candidate]

        tau50_take = has_candidate & (best_score >= PRIMARY_TAU)

        tau50_pred = dense.copy()
        tau50_pred[tau50_take] = best_class[tau50_take]

        i, u = scene_iu(
            direct_pred,
            gt,
            valid_gt,
        )
        direct_i, direct_u = add_iu(
            direct_i,
            direct_u,
            i,
            u,
        )

        i, u = scene_iu(
            tau50_pred,
            gt,
            valid_gt,
        )
        tau50_i, tau50_u = add_iu(
            tau50_i,
            tau50_u,
            i,
            u,
        )

        # -----------------------------------------------------------------
        # Reliability analysis only where benchmark GT is evaluable.
        # -----------------------------------------------------------------

        evaluated_candidates = has_candidate & valid_gt

        candidate_indices = np.flatnonzero(evaluated_candidates)
        scores = best_score[candidate_indices]

        if scores.size and (
            np.any(scores <= 0.0)
            or np.any(scores > 1.0)
        ):
            fail(
                f"{scene}: evaluated candidate scores outside (0,1]"
            )

        # np.digitize(..., right=True):
        # score in (0,.2] -> 1, ..., (.8,1] -> 5.
        bin_ids = np.digitize(
            scores,
            BIN_EDGES,
            right=True,
        ) - 1

        if bin_ids.size and (
            np.any(bin_ids < 0)
            or np.any(bin_ids >= len(BIN_LABELS))
        ):
            bad_scores = scores[
                (bin_ids < 0)
                | (bin_ids >= len(BIN_LABELS))
            ]
            fail(
                f"{scene}: agreement binning failed for scores "
                f"{bad_scores[:20]}"
            )

        if int(bin_ids.size) != int(np.sum(evaluated_candidates)):
            fail(f"{scene}: candidate/bin cardinality mismatch")

        scene_bins = [empty_counts() for _ in BIN_LABELS]

        for b in range(len(BIN_LABELS)):
            local = candidate_indices[bin_ids == b]

            dense_b = dense[local]
            sparse_b = best_class[local]
            gt_b = gt[local]

            base_mask = class_membership(gt_b, base_ids)
            novel_mask = class_membership(gt_b, novel_ids)

            update_counts(
                scene_bins[b],
                dense_b,
                sparse_b,
                gt_b,
                base_mask,
                novel_mask,
            )

            update_counts(
                global_bins[b],
                dense_b,
                sparse_b,
                gt_b,
                base_mask,
                novel_mask,
            )

        # Scene-level partition checksum.
        scene_eval_candidates = int(
            np.sum(evaluated_candidates)
        )

        if sum(x["n"] for x in scene_bins) != scene_eval_candidates:
            fail(
                f"{scene}: binned candidate count does not equal "
                f"evaluated candidate count"
            )

        n_all_candidates = int(np.sum(has_candidate))
        n_valid = int(np.sum(valid_gt))

        total_points += n_points
        all_candidate_count += n_all_candidates
        evaluated_point_count += n_valid
        evaluated_candidate_count += scene_eval_candidates

        scene_final = [
            finalize_counts(x)
            for x in scene_bins
        ]

        scene_rows.append(
            {
                "scene": scene,
                "n_points": n_points,
                "n_valid_gt": n_valid,
                "n_candidates_all_points": n_all_candidates,
                "n_candidates_valid_gt": scene_eval_candidates,
                "bins": {
                    BIN_LABELS[b]: scene_final[b]
                    for b in range(len(BIN_LABELS))
                },
            }
        )

        print(
            f"  points                 : {n_points:,}"
        )
        print(
            f"  valid GT points        : {n_valid:,} "
            f"({100.0*n_valid/n_points:.2f}%)"
        )
        print(
            f"  candidates, all points : {n_all_candidates:,} "
            f"({100.0*n_all_candidates/n_points:.2f}%)"
        )
        print(
            f"  candidates, valid GT   : {scene_eval_candidates:,}"
        )

    # ---------------------------------------------------------------------
    # Hard J1 population checksums.
    # ---------------------------------------------------------------------

    if total_points != EXPECTED_TOTAL_POINTS:
        fail(
            f"Total point checksum failed: {total_points:,} "
            f"!= {EXPECTED_TOTAL_POINTS:,}"
        )

    if all_candidate_count != EXPECTED_ALL_CANDIDATES:
        fail(
            f"All-point candidate checksum failed: "
            f"{all_candidate_count:,} != {EXPECTED_ALL_CANDIDATES:,}"
        )

    global_binned_count = sum(
        x["n"]
        for x in global_bins
    )

    if global_binned_count != evaluated_candidate_count:
        fail(
            f"Global bin checksum failed: {global_binned_count:,} "
            f"!= {evaluated_candidate_count:,}"
        )

    # ---------------------------------------------------------------------
    # Reconstruct J1 aggregate headline metrics.
    # ---------------------------------------------------------------------

    direct_metrics = metric_dict(
        direct_i,
        direct_u,
        base_ids,
        novel_ids,
    )

    tau50_metrics = metric_dict(
        tau50_i,
        tau50_u,
        base_ids,
        novel_ids,
    )

    check_close(
        "direct base",
        direct_metrics["base_mIoU"],
        EXPECTED_DIRECT["base"],
    )
    check_close(
        "direct novel",
        direct_metrics["novel_mIoU"],
        EXPECTED_DIRECT["novel"],
    )
    check_close(
        "direct HM",
        direct_metrics["HM"],
        EXPECTED_DIRECT["hm"],
    )

    check_close(
        "tau=.50 base",
        tau50_metrics["base_mIoU"],
        EXPECTED_TAU50["base"],
    )
    check_close(
        "tau=.50 novel",
        tau50_metrics["novel_mIoU"],
        EXPECTED_TAU50["novel"],
    )
    check_close(
        "tau=.50 HM",
        tau50_metrics["HM"],
        EXPECTED_TAU50["hm"],
    )

    final_bins = [
        finalize_counts(x)
        for x in global_bins
    ]

    # ---------------------------------------------------------------------
    # Output
    # ---------------------------------------------------------------------

    print("\n" + "=" * 110)
    print("J1 RECONSTRUCTION CHECKS — PASS")
    print("=" * 110)
    print(
        f"Total points              : "
        f"{total_points:,}  [expected {EXPECTED_TOTAL_POINTS:,}]"
    )
    print(
        f"Candidates, all points    : "
        f"{all_candidate_count:,}  "
        f"({100.0*all_candidate_count/total_points:.4f}%)"
    )
    print(
        f"Evaluated GT points       : "
        f"{evaluated_point_count:,}"
    )
    print(
        f"Candidates with valid GT  : "
        f"{evaluated_candidate_count:,}"
    )
    print(
        "Direct reconstruction     : "
        f"B={direct_metrics['base_mIoU']:.2f} "
        f"N={direct_metrics['novel_mIoU']:.2f} "
        f"HM={direct_metrics['HM']:.2f}"
    )
    print(
        "tau=.50 reconstruction    : "
        f"B={tau50_metrics['base_mIoU']:.2f} "
        f"N={tau50_metrics['novel_mIoU']:.2f} "
        f"HM={tau50_metrics['HM']:.2f}"
    )

    print("\n" + "=" * 110)
    print("AGREEMENT → CORRECTION RELIABILITY")
    print("=" * 110)

    header = (
        f"{'Agreement':<12}"
        f"{'N':>11}"
        f"{'Share':>10}"
        f"{'DenseAcc':>11}"
        f"{'PropPrec':>11}"
        f"{'Fix':>10}"
        f"{'Damage':>10}"
        f"{'Net':>10}"
        f"{'GT-Novel':>11}"
    )
    print(header)
    print("-" * len(header))

    for label, row in zip(BIN_LABELS, final_bins):
        share = (
            row["n"] / evaluated_candidate_count
            if evaluated_candidate_count
            else float("nan")
        )

        def pct(v, width):
            if v is None:
                return f"{'n/a':>{width}}"
            return f"{100.0*v:>{width-1}.2f}%"

        print(
            f"{label:<12}"
            f"{row['n']:>11,d}"
            f"{100.0*share:>9.2f}%"
            f"{pct(row['dense_accuracy_before'], 11)}"
            f"{pct(row['proposal_precision'], 11)}"
            f"{pct(row['fix_rate'], 10)}"
            f"{pct(row['damage_rate'], 10)}"
            f"{pct(row['net_rate'], 10)}"
            f"{pct(row['gt_novel_fraction'], 11)}"
        )

    print("-" * len(header))

    print("\nOUTCOME COUNTS BY AGREEMENT BIN")
    print("-" * 110)

    header2 = (
        f"{'Agreement':<12}"
        f"{'FIX':>12}"
        f"{'DAMAGE':>12}"
        f"{'BOTH CORR':>14}"
        f"{'BOTH WRONG':>14}"
        f"{'TOTAL':>12}"
    )
    print(header2)
    print("-" * len(header2))

    for label, row in zip(BIN_LABELS, final_bins):
        print(
            f"{label:<12}"
            f"{row['fix']:>12,d}"
            f"{row['damage']:>12,d}"
            f"{row['both_correct']:>14,d}"
            f"{row['both_wrong']:>14,d}"
            f"{row['n']:>12,d}"
        )

    # Descriptive monotonicity checks. These are NOT assumptions and therefore
    # do not fail the run; the data are allowed to contradict the hypothesis.
    precisions = np.asarray(
        [
            np.nan if x["proposal_precision"] is None
            else x["proposal_precision"]
            for x in final_bins
        ],
        dtype=np.float64,
    )
    damages = np.asarray(
        [
            np.nan if x["damage_rate"] is None
            else x["damage_rate"]
            for x in final_bins
        ],
        dtype=np.float64,
    )
    nets = np.asarray(
        [
            np.nan if x["net_rate"] is None
            else x["net_rate"]
            for x in final_bins
        ],
        dtype=np.float64,
    )

    finite_precision = precisions[np.isfinite(precisions)]
    finite_damage = damages[np.isfinite(damages)]
    finite_net = nets[np.isfinite(nets)]

    precision_nondec = bool(
        finite_precision.size <= 1
        or np.all(np.diff(finite_precision) >= -1e-12)
    )
    damage_noninc = bool(
        finite_damage.size <= 1
        or np.all(np.diff(finite_damage) <= 1e-12)
    )
    net_nondec = bool(
        finite_net.size <= 1
        or np.all(np.diff(finite_net) >= -1e-12)
    )

    print("\nDESCRIPTIVE TREND CHECKS — NOT USED FOR THRESHOLD SELECTION")
    print(
        f"Proposal precision non-decreasing : {precision_nondec}"
    )
    print(
        f"Damage rate non-increasing        : {damage_noninc}"
    )
    print(
        f"Net benefit non-decreasing        : {net_nondec}"
    )

    result = {
        "analysis": (
            "J2 cross-view agreement versus correction reliability"
        ),
        "definition": {
            "agreement": (
                "winning novel-class GSAM2 votes divided by all "
                "geometrically visible views"
            ),
            "bins": BIN_LABELS,
            "primary_tau_unchanged": PRIMARY_TAU,
            "rates_denominator": (
                "candidate corrections with valid benchmark GT "
                "within each agreement bin"
            ),
            "threshold_selection": False,
        },
        "checksums": {
            "n_scenes": len(scenes),
            "total_points": total_points,
            "expected_total_points": EXPECTED_TOTAL_POINTS,
            "all_candidate_points": all_candidate_count,
            "expected_all_candidate_points": EXPECTED_ALL_CANDIDATES,
            "evaluated_gt_points": evaluated_point_count,
            "evaluated_candidate_points": evaluated_candidate_count,
            "j1_direct_reconstruction": direct_metrics,
            "j1_tau50_reconstruction": tau50_metrics,
        },
        "aggregate_bins": {
            BIN_LABELS[b]: final_bins[b]
            for b in range(len(BIN_LABELS))
        },
        "trend_checks": {
            "proposal_precision_non_decreasing": precision_nondec,
            "damage_rate_non_increasing": damage_noninc,
            "net_rate_non_decreasing": net_nondec,
        },
        "per_scene": scene_rows,
        "runtime_sec": float(time.time() - start),
    }

    out = OUT_DIR / "gsam2_agreement_reliability5.json"

    with out.open("w") as f:
        json.dump(
            result,
            f,
            indent=2,
            allow_nan=False,
        )

    print(f"\nSaved: {out}")
    print(f"Runtime: {time.time()-start:.1f}s")
    print("\nJ2 COMPLETE — ALL HARD CONSISTENCY CHECKS PASSED")


if __name__ == "__main__":
    main()
