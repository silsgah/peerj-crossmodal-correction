
#!/usr/bin/env python3

import argparse
import sys
import types
import time
from pathlib import Path

import numpy as np


# These two were dense-only in the submitted ScanNet++ result.
SUBMISSION_FALLBACK = {
    "3864514494",
    "5942004064",
}

N_CLASSES = 30
N_BASE = 12
BASE_IDX = list(range(12))
NOVEL_IDX = list(range(12, 30))
TAU_IDENTITY = 0.15


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def hm(b, n):
    return 2.0 * b * n / (b + n) if (b + n) > 0 else 0.0


def main():

    args = parse_args()

    ROOT = Path(args.root)
    CGS3D = ROOT / "cgs3d"
    GFSVL = CGS3D / "GFS-VL"

    DATA = GFSVL / "data" / "ScanNetpp" / "val"
    PP_RAW = CGS3D / "data" / "scannetpp_raw" / "data"

    WEIGHT = (
        GFSVL
        / "pretrain_weights"
        / "3d_vlm_weight"
        / "sparseunet32_636.pth"
    )

    OUT = (
        ROOT
        / "rcasa"
        / "experiments"
        / "accv_rebuttal"
        / "scannetpp30_cache"
    )

    OUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # Compatibility restoration for the restored Lightning runtime.
    # ------------------------------------------------------------
    PLA = GFSVL / "pointcept" / "models" / "PLA"

    SOFTGROUP = (
        PLA
        / "pcseg"
        / "external_libs"
        / "softgroup_ops"
    )

    SOFTGROUP_BUILD = (
        SOFTGROUP
        / "build_torch251_glibc231"
    )

    POOL = (
        PLA
        / "pcseg"
        / "ops"
        / "pool_by_idx"
    )

    POOL_BUILD = (
        POOL
        / "build_torch251_glibc231"
    )

    # SharedArray binary is incompatible with restored GLIBC.
    SA = types.ModuleType("SharedArray")

    def unavailable(*args, **kwargs):
        raise RuntimeError(
            "SharedArray unexpectedly invoked during evaluation"
        )

    SA.create = unavailable
    SA.attach = unavailable
    SA.delete = unavailable
    SA.list = unavailable

    sys.modules["SharedArray"] = SA

    sys.path.insert(0, str(CGS3D))
    sys.path.insert(0, str(GFSVL))
    sys.path.insert(0, str(PLA))
    sys.path.insert(0, str(SOFTGROUP))
    sys.path.insert(0, str(SOFTGROUP_BUILD))
    sys.path.insert(0, str(POOL_BUILD))

    import torch

    import pool_by_idx as _pool_compat

    sys.modules[
        "pcseg.ops.pool_by_idx.pool_by_idx"
    ] = _pool_compat

    sys.modules[
        "pointcept.models.PLA.pcseg.ops.pool_by_idx.pool_by_idx"
    ] = _pool_compat

    import softgroup_ops

    print(
        "[setup] pool_by_idx:",
        _pool_compat.__file__,
        flush=True,
    )

    print(
        "[setup] softgroup_ops:",
        softgroup_ops.__file__,
        flush=True,
    )

    if "build_torch251_glibc231" not in _pool_compat.__file__:
        raise RuntimeError("wrong pool_by_idx binary")

    if "build_torch251_glibc231" not in softgroup_ops.__file__:
        raise RuntimeError("wrong softgroup_ops binary")

    from regionplc_dense_eval_scannetpp import (
        build_vlm,
        IoU,
        load_segment,
    )

    from sam3_lift_eval_scannetpp import (
        center_color,
        dense_predict,
        lift_sparse,
    )

    # ------------------------------------------------------------
    # Exact ScanNet++ GFS-PCS class setup.
    # ------------------------------------------------------------
    META = (
        GFSVL
        / "pointcept"
        / "datasets"
        / "preprocessing"
        / "scannetpp"
        / "metadata"
        / "semantic_benchmark"
    )

    sys.path.insert(0, str(META))

    import top100 as C

    base = list(C.CLASS_LABELS_BASE)

    novel = [
        c
        for c in C.CLASS_LABELS_BASE_NOVEL
        if c not in set(base)
    ]

    eval_names = base + novel

    assert len(base) == 12
    assert len(novel) == 18
    assert len(eval_names) == 30

    name_to_eval = {
        n: i
        for i, n in enumerate(eval_names)
    }

    names100 = list(C.CLASS_LABELS_100)

    raw_to_eval = np.full(
        len(names100),
        -1,
        dtype=np.int64,
    )

    for rid, name in enumerate(names100):
        if name in name_to_eval:
            raw_to_eval[rid] = name_to_eval[name]

    novel_eval_ids = list(range(12, 30))

    scenes = sorted(
        p.name
        for p in DATA.iterdir()
        if p.is_dir()
    )

    if args.limit > 0:
        scenes = scenes[:args.limit]

    print("=" * 88)
    print("ACCV SCANNET++ 30-WAY CACHE")
    print("=" * 88)
    print("DATA :", DATA)
    print("RAW  :", PP_RAW)
    print("OUT  :", OUT)
    print("scenes:", len(scenes))
    print(
        "forced submission fallbacks:",
        sorted(SUBMISSION_FALLBACK),
    )

    vlm, vlm_cfg = build_vlm(
        str(GFSVL),
        eval_names,
        str(WEIGHT),
    )

    voxel_scale = (
        vlm_cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale
    )

    acc_dense = IoU(N_CLASSES)
    acc_015 = IoU(N_CLASSES)

    t0 = time.time()

    for i, scene in enumerate(scenes, 1):

        out_file = OUT / f"{scene}.npz"

        if out_file.exists():

            z = np.load(out_file)

            dense = z["dense"].astype(np.int64)
            best_score = z["best_score"].astype(np.float32)
            best_eval = z["best_eval"].astype(np.int64)
            gt = z["gt"].astype(np.int64)
            valid = z["valid"].astype(bool)

            print(
                f"[{i}/{len(scenes)}] "
                f"{scene}: cached",
                flush=True,
            )

        else:

            sc = DATA / scene
            dslr = PP_RAW / scene / "dslr"

            coord_raw = np.load(
                sc / "coord.npy"
            ).astype(np.float32)

            color_np = np.load(
                sc / "color.npy"
            ).astype(np.float32)

            seg = load_segment(
                str(sc / "segment.npy")
            )

            coord_c, color_n = center_color(
                coord_raw,
                color_np,
            )

            dense, dense_conf = dense_predict(
                vlm,
                vlm_cfg,
                coord_c,
                color_n,
                voxel_scale,
            )

            force_dense = (
                scene in SUBMISSION_FALLBACK
            )

            has_masks = (
                dslr
                / "sam3_labels"
            ).is_dir()

            if has_masks and not force_dense:

                best_score, best_eval = lift_sparse(
                    coord_raw.astype(np.float64),
                    str(dslr),
                    novel_eval_ids,
                    1,
                )

                mode = "lift"

            else:

                best_score = np.zeros(
                    len(dense),
                    dtype=np.float32,
                )

                best_eval = np.full(
                    len(dense),
                    -1,
                    dtype=np.int64,
                )

                mode = (
                    "forced-dense"
                    if force_dense
                    else "missing-dense"
                )

            gt = np.where(
                (seg >= 0)
                & (seg < len(names100)),
                raw_to_eval[
                    np.clip(
                        seg,
                        0,
                        len(names100) - 1
                    )
                ],
                -1,
            )

            valid = gt >= 0

            np.savez_compressed(
                out_file,
                scene_id=np.array(scene),
                dense=dense.astype(np.int16),
                dense_conf=dense_conf.astype(np.float32),
                best_score=best_score.astype(np.float32),
                best_eval=best_eval.astype(np.int16),
                gt=gt.astype(np.int16),
                valid=valid.astype(bool),
            )

            print(
                f"[{i}/{len(scenes)}] "
                f"{scene}: "
                f"{len(dense):,} pts "
                f"mode={mode} "
                f"sparse={(best_eval >= 0).sum():,} "
                f"time={(time.time()-t0)/60:.1f}m",
                flush=True,
            )

        acc_dense.add(
            dense,
            gt,
            valid,
        )

        pred = dense.copy()

        take = (
            (best_eval >= 0)
            & (best_score >= TAU_IDENTITY)
        )

        pred[take] = best_eval[take]

        acc_015.add(
            pred,
            gt,
            valid,
        )

    bd = float(acc_dense.miou(BASE_IDX))
    nd = float(acc_dense.miou(NOVEL_IDX))

    bf = float(acc_015.miou(BASE_IDX))
    nf = float(acc_015.miou(NOVEL_IDX))

    print()
    print("=" * 88)
    print("IDENTITY CHECK")
    print("=" * 88)

    print(
        f"dense     base {bd:.2f} | "
        f"novel {nd:.2f} | "
        f"HM {hm(bd,nd):.2f}"
    )

    print(
        f"tau=0.15  base {bf:.2f} | "
        f"novel {nf:.2f} | "
        f"HM {hm(bf,nf):.2f}"
    )

    print(
        f"runtime min: "
        f"{(time.time()-t0)/60:.2f}"
    )


if __name__ == "__main__":
    main()
