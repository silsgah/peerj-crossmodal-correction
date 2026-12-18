
#!/usr/bin/env python3

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
from PIL import Image


N_CLASSES = 57
BASE = np.arange(12)
NOVEL = np.arange(12, 57)

TAU = 0.50

LEVELS = {
    "clean":    (0.000, 0.0),
    "mild":     (0.010, 0.5),
    "moderate": (0.020, 1.0),
    "strong":   (0.050, 2.0),
}

SEEDS = [20260827, 20260828, 20260829]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def hm(b, n):
    return 2.0*b*n/(b+n) if (b+n) > 0 else 0.0


def confusion(gt, pred, valid):
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)

    idx = g * N_CLASSES + p

    return np.bincount(
        idx,
        minlength=N_CLASSES*N_CLASSES
    ).reshape(N_CLASSES, N_CLASSES)


def metrics(conf):
    tp = np.diag(conf).astype(np.float64)

    ng = conf.sum(axis=1).astype(np.float64)
    npred = conf.sum(axis=0).astype(np.float64)

    denom = ng + npred - tp

    iou = np.divide(
        tp,
        denom,
        out=np.full(N_CLASSES, np.nan),
        where=denom > 0,
    )

    b = float(np.nanmean(iou[BASE]) * 100.0)
    n = float(np.nanmean(iou[NOVEL]) * 100.0)

    return b, n, hm(b, n)


def find_intrinsic(scene_dir):
    candidates = [
        scene_dir / "intrinsic" / "intrinsic_color.txt",
        scene_dir / "intrinsic_color.txt",
    ]

    for p in candidates:
        if p.is_file():
            K = np.loadtxt(p).astype(np.float64)
            return K[:3, :3]

    raise FileNotFoundError(
        f"intrinsic not found: {scene_dir}"
    )


def get_label_dir(scene_dir):
    p = scene_dir / "sam3_labels"

    if p.is_dir():
        return p

    found = list(scene_dir.rglob("sam3_labels"))

    if len(found) == 1:
        return found[0]

    raise FileNotFoundError(
        f"SAM3 label dir not uniquely found: {scene_dir}"
    )


def find_pose(scene_dir, stem):
    pose_dir = scene_dir / "pose"

    cands = [pose_dir / f"{stem}.txt"]

    digits = "".join(c for c in stem if c.isdigit())

    if digits:
        cands += [
            pose_dir / f"{digits}.txt",
            pose_dir / f"{int(digits)}.txt",
        ]

    for p in cands:
        if p.is_file():
            return p

    raise FileNotFoundError(
        f"pose not found for {stem}"
    )


def rng_for(scene, frame, seed):
    """
    Stable per-frame RNG independent of Python hash randomization.
    """
    key = f"{seed}|{scene}|{frame}".encode()
    h = hashlib.sha256(key).digest()

    x = int.from_bytes(
        h[:8],
        "little",
        signed=False,
    )

    return np.random.default_rng(x)


def unit_vector(rng):
    v = rng.normal(size=3)

    norm = np.linalg.norm(v)

    while norm < 1e-12:
        v = rng.normal(size=3)
        norm = np.linalg.norm(v)

    return v / norm


def axis_angle(axis, angle_rad):
    x, y, z = axis

    K = np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0],
    ], dtype=np.float64)

    I = np.eye(3)

    return (
        I
        + math.sin(angle_rad) * K
        + (1.0 - math.cos(angle_rad)) * (K @ K)
    )


def perturb_c2w(
    cam_to_world,
    scene,
    frame,
    seed,
    trans_mag,
    rot_deg,
):
    """
    Camera-local perturbation.

    Translation:
      fixed random local direction, scaled by trans_mag.

    Rotation:
      fixed random local axis, scaled by rot_deg.

    Within one seed, mild/moderate/strong use the same
    direction/axis and differ only in magnitude.
    """

    if trans_mag == 0.0 and rot_deg == 0.0:
        return cam_to_world.copy()

    rng = rng_for(
        scene,
        frame,
        seed,
    )

    t_dir_local = unit_vector(rng)
    r_axis_local = unit_vector(rng)

    Rcw = cam_to_world[:3, :3]
    tcw = cam_to_world[:3, 3]

    delta_R = axis_angle(
        r_axis_local,
        math.radians(rot_deg),
    )

    # local-frame rotational perturbation
    R_new = Rcw @ delta_R

    # local-frame translation converted to world coordinates
    t_new = (
        tcw
        + Rcw @ (t_dir_local * trans_mag)
    )

    out = np.eye(4, dtype=np.float64)

    out[:3, :3] = R_new
    out[:3, 3] = t_new

    return out


def lift(
    coord,
    scene_dir,
    scene,
    seed,
    trans_mag,
    rot_deg,
):
    K = find_intrinsic(scene_dir)

    label_dir = get_label_dir(scene_dir)

    labels = sorted(
        label_dir.glob("*.png")
    )

    N = len(coord)

    seen = np.zeros(
        N,
        dtype=np.uint16,
    )

    votes = np.zeros(
        (N, 45),
        dtype=np.uint16,
    )

    used = 0

    for lab_path in labels:

        pose_path = find_pose(
            scene_dir,
            lab_path.stem,
        )

        c2w = np.loadtxt(
            pose_path
        ).astype(np.float64)

        if (
            c2w.shape != (4,4)
            or not np.isfinite(c2w).all()
        ):
            continue

        c2w = perturb_c2w(
            c2w,
            scene,
            lab_path.stem,
            seed,
            trans_mag,
            rot_deg,
        )

        try:
            w2c = np.linalg.inv(c2w)
        except np.linalg.LinAlgError:
            continue

        xyz = (
            coord @ w2c[:3,:3].T
            + w2c[:3,3]
        )

        z = xyz[:,2]

        good_z = z > 1e-4

        if not np.any(good_z):
            continue

        lab = np.asarray(
            Image.open(lab_path)
        )

        if lab.ndim != 2:
            lab = lab[...,0]

        H, W = lab.shape

        proj = xyz @ K.T

        u = np.zeros(N, dtype=np.int64)
        v = np.zeros(N, dtype=np.int64)

        ids_z = np.flatnonzero(good_z)

        u[ids_z] = np.rint(
            proj[ids_z,0] / z[ids_z]
        ).astype(np.int64)

        v[ids_z] = np.rint(
            proj[ids_z,1] / z[ids_z]
        ).astype(np.int64)

        valid = (
            good_z
            & (u >= 0)
            & (u < W)
            & (v >= 0)
            & (v < H)
        )

        ids = np.flatnonzero(valid)

        if ids.size == 0:
            continue

        seen[ids] += 1

        pix = lab[
            v[ids],
            u[ids]
        ].astype(np.int64)

        take = (
            (pix >= 12)
            & (pix < 57)
        )

        if np.any(take):

            pids = ids[take]
            cls = pix[take] - 12

            np.add.at(
                votes,
                (pids, cls),
                1,
            )

        used += 1

    best_local = votes.argmax(axis=1)

    best_vote = votes[
        np.arange(N),
        best_local
    ]

    best_eval = (
        best_local + 12
    ).astype(np.int64)

    best_eval[
        best_vote == 0
    ] = -1

    score = np.zeros(
        N,
        dtype=np.float32,
    )

    ok = (
        (seen > 0)
        & (best_vote > 0)
    )

    score[ok] = (
        best_vote[ok].astype(np.float32)
        / seen[ok].astype(np.float32)
    )

    return best_eval, score, used


def main():

    args = parse_args()

    ROOT = Path(args.root)

    CACHE = (
        ROOT
        / "rcasa"
        / "experiments"
        / "accv_rebuttal"
        / "dense57"
    )

    FRAMES = (
        ROOT
        / "cgs3d"
        / "data"
        / "scannet"
        / "frames2d"
    )

    files = sorted(
        CACHE.glob("scene*.npz")
    )

    if args.limit > 0:
        files = files[:args.limit]

    print("=" * 92)
    print("ACCV POSE-PERTURBATION ROBUSTNESS")
    print("=" * 92)

    print("scenes :", len(files))
    print("tau    :", TAU)
    print("seeds  :", SEEDS)
    print()

    for name, (t, r) in LEVELS.items():
        print(
            f"{name:10s}: "
            f"{t*100:.1f} cm / {r:.1f} deg"
        )

    # ----------------------------------------------------
    # Dense confusion is seed-independent.
    # ----------------------------------------------------
    dense_conf = np.zeros(
        (N_CLASSES, N_CLASSES),
        dtype=np.int64,
    )

    scene_data = []

    for p in files:

        with np.load(
            p,
            allow_pickle=True
        ) as z:

            scene = str(z["scene_id"])

            rec = {
                "scene": scene,
                "dense": z["dense"].astype(np.int64),
                "gt": z["gt"].astype(np.int64),
                "valid": z["valid"].astype(bool),
                "coord": z["coord"].astype(np.float64),
            }

        dense_conf += confusion(
            rec["gt"],
            rec["dense"],
            rec["valid"],
        )

        scene_data.append(rec)

    dense_m = metrics(dense_conf)

    print()
    print(
        "dense        "
        f"base {dense_m[0]:6.2f} | "
        f"novel {dense_m[1]:6.2f} | "
        f"HM {dense_m[2]:6.2f}"
    )

    # ----------------------------------------------------
    # Clean only once.
    # Perturbed conditions repeated across 3 seeds.
    # ----------------------------------------------------
    results = {}

    conditions = [
        ("clean", SEEDS[0]),
    ]

    for level in [
        "mild",
        "moderate",
        "strong",
    ]:
        for seed in SEEDS:
            conditions.append(
                (level, seed)
            )

    for level, seed in conditions:

        trans, rot = LEVELS[level]

        conf = np.zeros(
            (N_CLASSES, N_CLASSES),
            dtype=np.int64,
        )

        any_count = 0
        pass_count = 0
        total_points = 0

        print()
        print(
            f"--- {level} "
            f"seed={seed} ---"
        )

        for i, rec in enumerate(
            scene_data,
            1
        ):

            best_eval, score, nframes = lift(
                rec["coord"],
                FRAMES / rec["scene"],
                rec["scene"],
                seed,
                trans,
                rot,
            )

            pred = rec["dense"].copy()

            has = best_eval >= 0

            take = (
                has
                & (score >= TAU)
            )

            pred[take] = best_eval[take]

            conf += confusion(
                rec["gt"],
                pred,
                rec["valid"],
            )

            any_count += int(
                has.sum()
            )

            pass_count += int(
                take.sum()
            )

            total_points += len(pred)

            if (
                i == 1
                or i % 25 == 0
                or i == len(scene_data)
            ):
                print(
                    f"[{i:3d}/{len(scene_data)}] "
                    f"{rec['scene']} "
                    f"frames={nframes}"
                )

        m = metrics(conf)

        key = (
            level
            if level == "clean"
            else f"{level}_seed{seed}"
        )

        results[key] = {
            "level": level,
            "seed": seed,
            "metrics": m,
            "any": 100.0*any_count/total_points,
            "passed": 100.0*pass_count/total_points,
        }

        print(
            f"{key:24s} "
            f"base {m[0]:6.2f} | "
            f"novel {m[1]:6.2f} | "
            f"HM {m[2]:6.2f} | "
            f"any {results[key]['any']:5.2f}% | "
            f"pass {results[key]['passed']:5.2f}%"
        )

    clean = results["clean"]["metrics"]

    # identity
    if len(files) == 312:
        expected = (
            46.44,
            26.42,
            33.68,
        )

        if any(
            abs(a-b) > 0.035
            for a,b in zip(
                clean,
                expected,
            )
        ):
            raise RuntimeError(
                f"clean identity mismatch: "
                f"got={clean}, expected={expected}"
            )

        print()
        print("CLEAN IDENTITY: PASS")

    print()
    print("=" * 92)
    print("SUMMARY")
    print("=" * 92)

    print(
        f"{'dense':10s} "
        f"base {dense_m[0]:6.2f} | "
        f"novel {dense_m[1]:6.2f} | "
        f"HM {dense_m[2]:6.2f}"
    )

    print(
        f"{'clean':10s} "
        f"base {clean[0]:6.2f} | "
        f"novel {clean[1]:6.2f} | "
        f"HM {clean[2]:6.2f}"
    )

    for level in [
        "mild",
        "moderate",
        "strong",
    ]:

        vals = [
            results[
                f"{level}_seed{s}"
            ]["metrics"]
            for s in SEEDS
        ]

        vals = np.asarray(vals)

        mean = vals.mean(axis=0)
        std = vals.std(
            axis=0,
            ddof=1
        )

        print(
            f"{level:10s} "
            f"base {mean[0]:6.2f}±{std[0]:.2f} | "
            f"novel {mean[1]:6.2f}±{std[1]:.2f} | "
            f"HM {mean[2]:6.2f}±{std[2]:.2f} | "
            f"ΔHM {mean[2]-clean[2]:+6.2f}"
        )

    print()
    print("POSE ROBUSTNESS COMPLETE")


if __name__ == "__main__":
    main()
