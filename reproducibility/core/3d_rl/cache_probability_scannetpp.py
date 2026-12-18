#!/usr/bin/env python3

import os
import sys
import json
import time
import argparse

import numpy as np
import torch
from PIL import Image

from regionplc_dense_eval_scannetpp import (
    build_vlm,
    construct_input,
    grid_dedup,
    load_segment,
)
from sam3_lift_eval_scannetpp import (
    center_color,
    find_transforms,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Distribution-preserving ScanNet++ RegionPLC + SAM3 cache"
    )
    p.add_argument("--gfsvl_dir", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--pp_raw_root", required=True)
    p.add_argument("--vlm_weight", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--scenes", required=True,
                   help="comma-separated scene ids")
    p.add_argument("--min_views", required=True, type=int,
                   help="must match historical evaluator exactly")
    p.add_argument("--frame_stride", default=1, type=int)
    return p.parse_args()


def dense_predict_with_prob(vlm, vlm_cfg, coord_c, color_n, voxel_scale):
    """
    RegionPLC prediction preserving the complete 30-way softmax distribution.

    Voxel representatives are scored exactly as in the historical evaluator,
    then predictions/confidences/probabilities are broadcast to full point
    resolution through the same inverse voxel map.
    """
    base_grid = 1.0 / float(voxel_scale)

    for grid in (base_grid, base_grid * 2, base_grid * 4):
        try:
            idx_first, inverse = grid_dedup(coord_c, grid)

            coord = torch.from_numpy(coord_c[idx_first]).cuda()
            color = torch.from_numpy(color_n[idx_first]).cuda()

            try:
                with torch.no_grad():
                    d = construct_input(coord, color, vlm_cfg)
                    vlm(d)

                    scores = (
                        vlm.task_head
                        .forward_ret_dict["seg_scores"]
                        .float()
                    )                                      # [Nrep,30]

                    prob = torch.softmax(scores, dim=-1)   # [Nrep,30]
                    conf_v, pred_v = prob.max(dim=-1)

                    # Cast BEFORE inverse expansion to avoid a temporary
                    # full-resolution float32 [N,30] allocation.
                    prob_v = (
                        prob.cpu()
                        .numpy()
                        .astype(np.float16)
                    )
                    pred_v = (
                        pred_v.cpu()
                        .numpy()
                        .reshape(-1)
                        .astype(np.int16)
                    )
                    conf_v = (
                        conf_v.cpu()
                        .numpy()
                        .reshape(-1)
                        .astype(np.float16)
                    )

            finally:
                del coord, color
                torch.cuda.empty_cache()

            if grid != base_grid:
                print(
                    f"  [oom-retry] dense grid {grid:.5f} "
                    f"-> {len(idx_first)} reps"
                )

            dense = pred_v[inverse]
            conf = conf_v[inverse]
            d_prob = prob_v[inverse]

            return dense, conf, d_prob, len(idx_first), grid

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()

    raise torch.cuda.OutOfMemoryError(
        "dense forward OOM even at coarsest grid"
    )


def lift_sparse_distribution(
    coord_raw,
    dslr_dir,
    novel_eval_ids,
    min_views,
    frame_stride=1,
):
    """
    Exact ScanNet++ projection path from sam3_lift_eval_scannetpp.py,
    but preserve all non-zero per-class cross-view scores before argmax.

    Returns sparse COO in the common 30-class evaluation index space.
    """
    N = coord_raw.shape[0]
    P = len(novel_eval_ids)

    eid_to_col = {
        e: j for j, e in enumerate(novel_eval_ids)
    }

    votes = np.zeros((N, P), np.float32)
    seen_raw = np.zeros(N, np.float32)

    # Identical mesh -> DSLR-pose transformation to historical evaluator.
    coord_pose = (
        coord_raw[:, [1, 0, 2]]
        * np.array([1.0, 1.0, -1.0])
    )

    hom = np.concatenate(
        [
            coord_pose,
            np.ones((N, 1), np.float64),
        ],
        axis=1,
    ).T

    tf_path = find_transforms(dslr_dir)
    sam_dir = os.path.join(dslr_dir, "sam3_labels")

    if tf_path is None or not os.path.isdir(sam_dir):
        print(
            f"  [warn] missing transforms/SAM3 masks: {dslr_dir}"
        )
        return (
            np.empty(0, np.int32),
            np.empty(0, np.int16),
            np.empty(0, np.float32),
            seen_raw,
            np.zeros(N, np.float32),
            np.full(N, -1, np.int16),
            0,
        )

    with open(tf_path, "r") as f:
        T = json.load(f)

    def global_value(k):
        return T[k] if k in T else None

    gfx = global_value("fl_x")
    gfy = global_value("fl_y")
    gcx = global_value("cx")
    gcy = global_value("cy")
    gW = global_value("w")
    gH = global_value("h")

    frames = (
        list(T.get("frames", []))
        + list(T.get("test_frames", []))
    )

    used = 0

    for fr in frames[::frame_stride]:
        name = os.path.splitext(
            os.path.basename(fr["file_path"])
        )[0]

        png = os.path.join(
            sam_dir,
            f"{name}.png",
        )

        if not os.path.isfile(png):
            continue

        fx = fr.get("fl_x", gfx)
        fy = fr.get("fl_y", gfy)
        cx = fr.get("cx", gcx)
        cy = fr.get("cy", gcy)
        W = fr.get("w", gW)
        Hh = fr.get("h", gH)

        if None in (fx, fy, cx, cy):
            continue

        lab = np.asarray(
            Image.open(png)
        ).astype(np.int64)

        H, Wl = lab.shape

        if W and abs(Wl - W) > 1:
            sx = Wl / float(W)
            sy = H / float(Hh)

            fx *= sx
            cx *= sx
            fy *= sy
            cy *= sy

        c2w_gl = np.asarray(
            fr["transform_matrix"],
            dtype=np.float64,
        )

        c2w_cv = (
            c2w_gl
            @ np.diag(
                [1.0, -1.0, -1.0, 1.0]
            )
        )

        cam = (
            np.linalg.inv(c2w_cv)
            @ hom
        ).T[:, :3]

        z = cam[:, 2]

        # Avoid warnings for points behind/at camera.
        good_z = z > 1e-4

        u = np.zeros(N, np.int64)
        v = np.zeros(N, np.int64)

        u[good_z] = np.rint(
            fx * cam[good_z, 0] / z[good_z] + cx
        ).astype(np.int64)

        v[good_z] = np.rint(
            fy * cam[good_z, 1] / z[good_z] + cy
        ).astype(np.int64)

        valid = (
            good_z
            & (u >= 0)
            & (u < Wl)
            & (v >= 0)
            & (v < H)
        )

        seen_raw += valid

        idx = np.where(valid)[0]

        e = lab[
            v[idx],
            u[idx],
        ]

        # Same vote semantics as historical evaluator.
        for lab_id in np.unique(e):
            lab_id = int(lab_id)

            if (
                lab_id <= 0
                or lab_id not in eid_to_col
            ):
                continue

            pts = idx[e == lab_id]

            votes[
                pts,
                eid_to_col[lab_id],
            ] += 1.0

        used += 1

    print(
        f"  [lift] {used} posed frames "
        f"with masks projected"
    )

    # Exactly the denominator used by historical implementation.
    seen_safe = np.maximum(
        seen_raw,
        1.0,
    )

    score = votes / seen_safe[:, None]

    # Historical hard result retained only as a parity diagnostic.
    best_col = score.argmax(axis=1)
    best_score = score[
        np.arange(N),
        best_col,
    ]

    novel_array = np.asarray(
        novel_eval_ids,
        dtype=np.int16,
    )

    best_eval = novel_array[
        best_col
    ].copy()

    best_eval[
        (best_score <= 0)
        | (seen_safe < min_views)
    ] = -1

    # Preserve every non-zero semantic hypothesis as COO.
    rows, cols = np.nonzero(score > 0)

    s_pt = rows.astype(np.int32)
    s_concept = novel_array[
        cols
    ].astype(np.int16)
    s_val = score[
        rows,
        cols,
    ].astype(np.float32)

    return (
        s_pt,
        s_concept,
        s_val,
        seen_raw.astype(np.float32),
        best_score.astype(np.float32),
        best_eval.astype(np.int16),
        used,
    )


def dense_diagnostics(d_prob, d_hyp, chunk=200_000):
    n = len(d_hyp)

    mass_min = np.inf
    mass_max = -np.inf
    mass_sum = 0.0
    agree = 0

    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)

        p = np.asarray(
            d_prob[lo:hi],
            dtype=np.float32,
        )

        mass = p.sum(axis=1)

        mass_min = min(
            mass_min,
            float(mass.min()),
        )
        mass_max = max(
            mass_max,
            float(mass.max()),
        )
        mass_sum += float(mass.sum())

        agree += int(
            (
                p.argmax(axis=1)
                == d_hyp[lo:hi]
            ).sum()
        )

    return {
        "mean_mass": mass_sum / n,
        "min_mass": mass_min,
        "max_mass": mass_max,
        "argmax_agree": agree / n,
    }


def main():
    args = parse_args()

    os.makedirs(
        args.out_dir,
        exist_ok=True,
    )

    # Exact GFS-VL ScanNet++ class definition.
    sys.path.insert(
        0,
        os.path.join(
            args.gfsvl_dir,
            "pointcept/datasets/preprocessing/"
            "scannetpp/metadata/semantic_benchmark",
        ),
    )

    import top100 as C

    base = list(
        C.CLASS_LABELS_BASE
    )

    novel = [
        c
        for c in C.CLASS_LABELS_BASE_NOVEL
        if c not in set(base)
    ]

    eval_names = base + novel

    if (
        len(base) != 12
        or len(novel) != 18
        or len(eval_names) != 30
    ):
        raise RuntimeError(
            f"Unexpected ScanNet++ class space: "
            f"base={len(base)} novel={len(novel)} "
            f"total={len(eval_names)}"
        )

    BASE_IDX = np.arange(
        0,
        len(base),
        dtype=np.int16,
    )

    NOVEL_IDX = np.arange(
        len(base),
        len(eval_names),
        dtype=np.int16,
    )

    names100 = list(
        C.CLASS_LABELS_100
    )

    name_to_eval = {
        n: i
        for i, n in enumerate(eval_names)
    }

    raw_to_eval = np.full(
        len(names100),
        -1,
        dtype=np.int16,
    )

    for rid, nm in enumerate(names100):
        if nm in name_to_eval:
            raw_to_eval[rid] = name_to_eval[nm]

    print(
        f"[classes] base={len(base)} "
        f"novel={len(novel)} "
        f"total={len(eval_names)}"
    )

    vlm, vlm_cfg = build_vlm(
        args.gfsvl_dir,
        eval_names,
        args.vlm_weight,
    )

    voxel_scale = (
        vlm_cfg.DATA_CONFIG
        .DATA_PROCESSOR
        .voxel_scale
    )

    scenes = [
        s.strip()
        for s in args.scenes.split(",")
        if s.strip()
    ]

    for si, scene in enumerate(scenes, 1):

        out = os.path.join(
            args.out_dir,
            f"{scene}.npz",
        )

        print(
            f"\n[{si}/{len(scenes)}] "
            f"{scene}"
        )

        sc = os.path.join(
            args.data_root,
            scene,
        )

        dslr = os.path.join(
            args.pp_raw_root,
            scene,
            "dslr",
        )

        coord_raw = np.load(
            os.path.join(sc, "coord.npy")
        ).astype(np.float32)

        color_np = np.load(
            os.path.join(sc, "color.npy")
        ).astype(np.float32)

        seg = load_segment(
            os.path.join(sc, "segment.npy")
        )

        if not (
            len(coord_raw)
            == len(color_np)
            == len(seg)
        ):
            raise RuntimeError(
                f"{scene}: input shape mismatch"
            )

        coord_c, color_n = center_color(
            coord_raw,
            color_np,
        )

        td = time.time()

        (
            d_hyp,
            d_conf,
            d_prob,
            n_rep,
            grid_used,
        ) = dense_predict_with_prob(
            vlm,
            vlm_cfg,
            coord_c,
            color_n,
            voxel_scale,
        )

        td = time.time() - td

        ts = time.time()

        (
            s_pt,
            s_concept,
            s_val,
            seen,
            s_best_score,
            s_best_eval,
            n_frames,
        ) = lift_sparse_distribution(
            coord_raw.astype(np.float64),
            dslr,
            NOVEL_IDX.tolist(),
            args.min_views,
            args.frame_stride,
        )

        ts = time.time() - ts

        # Same raw-100 -> eval-30 mapping as historical evaluator.
        gt = np.full(
            len(seg),
            -1,
            dtype=np.int16,
        )

        valid_raw = (
            (seg >= 0)
            & (seg < len(names100))
        )

        gt[valid_raw] = raw_to_eval[
            seg[valid_raw]
        ]

        valid = gt >= 0

        diag = dense_diagnostics(
            d_prob,
            d_hyp,
        )

        print(
            "  [dense] "
            f"points={len(coord_raw):,} "
            f"reps={n_rep:,} "
            f"grid={grid_used:.6f}"
        )

        print(
            "  [d_prob] "
            f"mass mean={diag['mean_mass']:.6f} "
            f"range="
            f"{diag['min_mass']:.6f}.."
            f"{diag['max_mass']:.6f} "
            f"argmax_agree="
            f"{diag['argmax_agree']*100:.4f}%"
        )

        print(
            "  [sparse] "
            f"frames={n_frames} "
            f"entries={len(s_pt):,} "
            f"points_with_any="
            f"{len(np.unique(s_pt)):,}"
        )

        print(
            f"  [timing] dense={td:.2f}s "
            f"sparse={ts:.2f}s"
        )

        np.savez_compressed(
            out,

            scene=np.asarray(scene),

            coord=coord_raw.astype(np.float32),

            gt=gt,
            valid=valid,

            d_hyp=d_hyp.astype(np.int16),
            d_conf=d_conf.astype(np.float16),
            d_prob=d_prob.astype(np.float16),

            s_pt=s_pt.astype(np.int32),
            s_concept=s_concept.astype(np.int16),
            s_val=s_val.astype(np.float32),
            seen=seen.astype(np.float32),

            # Historical sparse collapse retained ONLY for parity checks.
            s_best_score=s_best_score.astype(np.float32),
            s_best_eval=s_best_eval.astype(np.int16),

            concept_names=np.asarray(
                eval_names,
                dtype="<U128",
            ),

            base_idx=BASE_IDX,
            novel_idx=NOVEL_IDX,

            min_views=np.asarray(
                args.min_views,
                dtype=np.int16,
            ),

            frame_stride=np.asarray(
                args.frame_stride,
                dtype=np.int16,
            ),
        )

        print(
            f"  [saved] {out}"
        )


if __name__ == "__main__":
    main()
