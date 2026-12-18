"""
J1: GSAM2 cross-view verification diagnostic.

Purpose
-------
Test whether the training-free cross-view correction mechanism previously
evaluated with SAM3 exhibits the same qualitative behaviour when the sparse
2D evidence source is replaced by GroundingDINO + SAM2.1.

This script is deliberately isolated from existing RCASA/WACV experiments.
It READS existing RegionPLC caches and GSAM2 outputs but modifies none of them.

Methods
-------
Dense:
    Frozen RegionPLC prediction.

Direct:
    If any visible view supplies a GSAM2 novel-class vote, overwrite the
    dense prediction with the winning GSAM2 novel class.

Consensus(tau):
    Overwrite only when:
        votes(winning novel class) / number of visible views >= tau

The denominator follows the original training-free GFSPCS lifting rule:
all geometrically visible views count in `seen`, whether or not GSAM2
produces a mask at that point.

Evaluation remains in the native 200-concept space. mIoU is averaged over
the established 12 base and 45 novel ScanNet200 GFSS classes.
"""

from pathlib import Path
import json
import os
import time

import numpy as np

from rcasa_3d.probability_fusion_eval import load_scene_with_prob
from rcasa_3d.cache import load_class_space
from rcasa_3d.regime_analysis import scene_iu, metrics_from_iu


EXPERIMENT_ROOT = Path(os.environ.get("PEERJ_EXPERIMENT_ROOT", "/path/to/experiment-root"))
RL = Path(os.environ.get("PEERJ_RL_ROOT", str(EXPERIMENT_ROOT / "3D-RL")))
VISUAL = Path(os.environ.get("PEERJ_VISUALPROMPT_ROOT", str(EXPERIMENT_ROOT / "VisualPromptGFSS")))

CACHE_ROOT = RL / "outputs/pipeline_cache_prob_full312"
HARD_ROOT = RL / "masks_gdino_sam2/source_indep5_hard10"
FRAMES_ROOT = RL / "data/frames2d"

GT_ROOT = os.environ.get("PEERJ_SCANNET200_ROOT", str(EXPERIMENT_ROOT / "datasets/GFS_PCS/ScanNet200"))
GFSVL = VISUAL / "GFS-VL"

SCENE_FILE = RL / "gsam2_source_indep5_scenes.txt"

OUT_DIR = RL / "journal_ivc/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TAUS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]


def load_pose(frames_scene: Path, stem: str):
    p = frames_scene / "pose" / f"{stem}.txt"

    if not p.is_file():
        return None

    pose = np.loadtxt(p).astype(np.float64)

    if pose.shape != (4, 4):
        return None

    if not np.isfinite(pose).all():
        return None

    return pose


def load_K(frames_scene: Path):
    p = frames_scene / "intrinsic" / "intrinsic_color.txt"

    K = np.loadtxt(p).astype(np.float64)

    if K.shape == (4, 4):
        K = K[:3, :3]

    if K.shape != (3, 3):
        raise RuntimeError(
            f"Unexpected intrinsic shape: {K.shape}"
        )

    return K


def lift_gsam2_hard(scene, coord, novel_ids):
    """
    Lift the existing hard GSAM2 masks onto the RegionPLC point cloud.

    The hard GSAM2 files contain canonical 200-way concept IDs.

    Only established GFSS NOVEL classes are allowed to propose an overwrite,
    matching the original paper's sparse novel branch.

    Returns
    -------
    best_score : [N] float32
        Winning novel-class votes divided by all geometrically visible views.

    best_class : [N] int64
        Winning canonical 200-way novel concept ID, or -1.

    seen : [N] float32
        Number of geometrically visible GSAM2 frames.

    n_frames : int
        Number of successfully processed frames.
    """

    frames_scene = FRAMES_ROOT / scene
    masks_scene = HARD_ROOT / scene

    files = sorted(masks_scene.glob("*.npz"))

    if len(files) != 10:
        raise RuntimeError(
            f"{scene}: expected exactly 10 hard GSAM2 files, "
            f"found {len(files)}"
        )

    K = load_K(frames_scene)

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    N = coord.shape[0]

    novel_ids = np.asarray(novel_ids, dtype=np.int64)
    novel_set = set(int(x) for x in novel_ids)

    id_to_col = {
        int(cid): j
        for j, cid in enumerate(novel_ids)
    }

    votes = np.zeros(
        (N, len(novel_ids)),
        dtype=np.float32,
    )

    seen = np.zeros(
        N,
        dtype=np.float32,
    )

    hom = np.concatenate(
        [
            coord,
            np.ones((N, 1), dtype=np.float32),
        ],
        axis=1,
    ).T

    n_frames = 0

    for p in files:

        pose = load_pose(
            frames_scene,
            p.stem,
        )

        if pose is None:
            print(
                f"  [warn] {scene}/{p.stem}: "
                "invalid or missing pose"
            )
            continue

        with np.load(p) as z:

            H = int(z["H"])
            W = int(z["W"])

            concept_ids = np.asarray(
                z["concept_ids"],
                dtype=np.int64,
            )

            packed_masks = np.asarray(
                z["masks"],
            )

        if packed_masks.shape[0] != concept_ids.size:
            raise RuntimeError(
                f"{scene}/{p.stem}: concept/mask count mismatch"
            )

        cam = (
            np.linalg.inv(pose) @ hom
        ).T[:, :3]

        zz = cam[:, 2]

        with np.errstate(
            divide="ignore",
            invalid="ignore",
        ):
            u = (
                fx * cam[:, 0] / zz + cx
            ).round().astype(np.int64)

            v = (
                fy * cam[:, 1] / zz + cy
            ).round().astype(np.int64)

        valid = (
            (zz > 1e-4)
            & (u >= 0)
            & (u < W)
            & (v >= 0)
            & (v < H)
        )

        seen += valid.astype(np.float32)

        idx = np.flatnonzero(valid)

        if idx.size == 0:
            n_frames += 1
            continue

        flat = v[idx] * W + u[idx]

        for cid, packed in zip(
            concept_ids,
            packed_masks,
        ):
            cid = int(cid)

            # Original sparse branch is novel-only.
            if cid not in novel_set:
                continue

            mask = np.unpackbits(
                packed,
                count=H * W,
            ).astype(bool)

            hit = idx[mask[flat]]

            if hit.size:
                votes[
                    hit,
                    id_to_col[cid],
                ] += 1.0

        n_frames += 1

    # Match the original denominator behaviour:
    # points never geometrically visible receive no usable sparse proposal.
    seen_safe = np.maximum(
        seen,
        1.0,
    )

    scores = (
        votes
        / seen_safe[:, None]
    )

    best_col = scores.argmax(axis=1)

    best_score = scores[
        np.arange(N),
        best_col,
    ]

    best_class = novel_ids[
        best_col
    ].astype(np.int64)

    best_class[
        best_score <= 0.0
    ] = -1

    return (
        best_score.astype(np.float32),
        best_class,
        seen,
        n_frames,
    )


def metric_dict(i, u, base_ids, novel_ids):
    m = metrics_from_iu(
        i,
        u,
        base_ids,
        novel_ids,
    )

    return {
        "base_mIoU":
            100.0 * float(m["base_mIoU"]),
        "novel_mIoU":
            100.0 * float(m["novel_mIoU"]),
        "HM":
            100.0 * float(m["HM"]),
    }


def main():

    start = time.time()

    scenes = [
        x.strip()
        for x in SCENE_FILE.read_text().splitlines()
        if x.strip()
    ]

    if len(scenes) != 5:
        raise RuntimeError(
            f"Expected 5 diagnostic scenes, got {len(scenes)}: {scenes}"
        )

    _, base_ids, novel_ids = load_class_space(
        GFSVL
    )

    base_ids = np.asarray(
        base_ids,
        dtype=np.int64,
    )

    novel_ids = np.asarray(
        novel_ids,
        dtype=np.int64,
    )

    print("=" * 80)
    print("GSAM2 CROSS-VIEW VERIFICATION — 5-SCENE DIAGNOSTIC")
    print("=" * 80)
    print(f"scenes       : {len(scenes)}")
    print(f"base classes : {len(base_ids)}")
    print(f"novel classes: {len(novel_ids)}")
    print("sparse source: GroundingDINO + SAM2.1 hard semantic masks")
    print("dense source : frozen RegionPLC cache")
    print("direct       : any novel GSAM2 vote")
    print("consensus    : winning novel votes / geometrically visible views")
    print("existing files are READ ONLY")
    print("=" * 80)

    method_names = [
        "dense_only",
        "direct_any",
        *[
            f"consensus_{tau:.2f}"
            for tau in TAUS
        ],
    ]

    aggregate = {
        name: [
            np.zeros(
                200,
                dtype=np.int64,
            ),
            np.zeros(
                200,
                dtype=np.int64,
            ),
        ]
        for name in method_names
    }

    total_points = 0

    overwrite_counts = {
        name: 0
        for name in method_names
        if name != "dense_only"
    }

    candidate_count = 0
    visible_count = 0

    scene_results = []

    for si, scene in enumerate(
        scenes,
        1,
    ):

        print(
            f"\n[{si}/{len(scenes)}] {scene}"
        )

        cache_path = (
            CACHE_ROOT
            / f"{scene}.npz"
        )

        sc = load_scene_with_prob(
            str(cache_path),
            GT_ROOT,
        )

        if sc is None:
            raise RuntimeError(
                f"{scene}: GT/cache alignment failed"
            )

        with np.load(
            cache_path
        ) as z:
            coord = np.asarray(
                z["coord"],
                dtype=np.float32,
            )

        dense = np.asarray(
            sc["d_hyp"],
            dtype=np.int64,
        )

        if coord.shape[0] != sc["n_points"]:
            raise RuntimeError(
                f"{scene}: coordinate/cache point mismatch"
            )

        if dense.shape[0] != sc["n_points"]:
            raise RuntimeError(
                f"{scene}: dense/cache point mismatch"
            )

        t0 = time.time()

        (
            best_score,
            best_class,
            seen,
            n_frames,
        ) = lift_gsam2_hard(
            scene,
            coord,
            novel_ids,
        )

        has_candidate = (
            (best_score > 0.0)
            & (best_class >= 0)
        )

        predictions = {
            "dense_only":
                dense.copy()
        }

        # Exact matched direct-overwrite control:
        # any valid novel sparse vote.
        direct = dense.copy()

        direct[
            has_candidate
        ] = best_class[
            has_candidate
        ]

        predictions[
            "direct_any"
        ] = direct

        for tau in TAUS:

            name = (
                f"consensus_{tau:.2f}"
            )

            pred = dense.copy()

            take = (
                has_candidate
                & (best_score >= tau)
            )

            pred[
                take
            ] = best_class[
                take
            ]

            predictions[name] = pred

        n_points = int(
            sc["n_points"]
        )

        total_points += n_points

        visible_count += int(
            np.count_nonzero(
                seen > 0
            )
        )

        candidate_count += int(
            np.count_nonzero(
                has_candidate
            )
        )

        overwrite_counts[
            "direct_any"
        ] += int(
            np.count_nonzero(
                has_candidate
            )
        )

        for tau in TAUS:

            name = (
                f"consensus_{tau:.2f}"
            )

            overwrite_counts[
                name
            ] += int(
                np.count_nonzero(
                    has_candidate
                    & (best_score >= tau)
                )
            )

        row = {
            "scene": scene,
            "n_points": n_points,
            "n_frames": int(
                n_frames
            ),
            "visible_points": int(
                np.count_nonzero(
                    seen > 0
                )
            ),
            "candidate_points": int(
                np.count_nonzero(
                    has_candidate
                )
            ),
            "methods": {},
        }

        for name in method_names:

            i, u = scene_iu(
                predictions[name],
                sc["gt"],
                sc["valid"],
            )

            aggregate[name][0] += i
            aggregate[name][1] += u

            row[
                "methods"
            ][name] = metric_dict(
                i,
                u,
                base_ids,
                novel_ids,
            )

        scene_results.append(
            row
        )

        print(
            f"  points       : "
            f"{n_points:,}"
        )

        print(
            f"  frames       : "
            f"{n_frames}"
        )

        print(
            f"  visible      : "
            f"{row['visible_points']:,} "
            f"({100.0*row['visible_points']/n_points:.2f}%)"
        )

        print(
            f"  candidates   : "
            f"{row['candidate_points']:,} "
            f"({100.0*row['candidate_points']/n_points:.2f}%)"
        )

        print(
            "  HM           : "
            + " | ".join(
                f"{name}="
                f"{row['methods'][name]['HM']:.2f}"
                for name in method_names
            )
        )

        print(
            f"  elapsed      : "
            f"{time.time()-t0:.1f}s"
        )

    official = {}

    for name in method_names:

        official[name] = metric_dict(
            aggregate[name][0],
            aggregate[name][1],
            base_ids,
            novel_ids,
        )

        if name == "dense_only":
            official[name][
                "overwrite_coverage_pct"
            ] = 0.0
        else:
            official[name][
                "overwrite_coverage_pct"
            ] = (
                100.0
                * overwrite_counts[name]
                / total_points
            )

    direct_hm = official[
        "direct_any"
    ]["HM"]

    for name in method_names:

        official[name][
            "delta_HM_vs_direct"
        ] = (
            official[name]["HM"]
            - direct_hm
        )

    print("\n" + "=" * 80)
    print("AGGREGATE RESULTS — FIVE SCENES")
    print("=" * 80)

    print(
        f"{'Method':<20}"
        f"{'Base':>10}"
        f"{'Novel':>10}"
        f"{'HM':>10}"
        f"{'Coverage':>12}"
        f"{'ΔHM vs Direct':>15}"
    )

    print("-" * 80)

    for name in method_names:

        m = official[name]

        print(
            f"{name:<20}"
            f"{m['base_mIoU']:>10.2f}"
            f"{m['novel_mIoU']:>10.2f}"
            f"{m['HM']:>10.2f}"
            f"{m['overwrite_coverage_pct']:>11.2f}%"
            f"{m['delta_HM_vs_direct']:>15.2f}"
        )

    print("-" * 80)

    print(
        f"visible coverage : "
        f"{100.0*visible_count/total_points:.2f}%"
    )

    print(
        f"GSAM2 candidates : "
        f"{100.0*candidate_count/total_points:.2f}%"
    )

    primary = official[
        "consensus_0.50"
    ]

    print("\nPRIMARY PRE-SPECIFIED COMPARISON")

    print(
        f"Direct any-vote HM : "
        f"{direct_hm:.2f}"
    )

    print(
        f"Consensus tau=.50  : "
        f"{primary['HM']:.2f}"
    )

    print(
        f"Delta HM           : "
        f"{primary['HM']-direct_hm:+.2f}"
    )

    result = {
        "experiment":
            "gsam2_cross_view_verification_5scene",
        "scenes":
            scenes,
        "base_ids":
            base_ids.tolist(),
        "novel_ids":
            novel_ids.tolist(),
        "thresholds":
            TAUS,
        "total_points":
            int(total_points),
        "visible_points":
            int(visible_count),
        "candidate_points":
            int(candidate_count),
        "official":
            official,
        "per_scene":
            scene_results,
        "runtime_sec":
            float(time.time()-start),
    }

    out = (
        OUT_DIR
        / "gsam2_consensus5_results.json"
    )

    with out.open(
        "w"
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print(
        f"\nSaved: {out}"
    )

    print(
        f"Runtime: "
        f"{time.time()-start:.1f}s"
    )


if __name__ == "__main__":
    main()
