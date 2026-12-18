#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


RL = Path(os.environ.get("PEERJ_DOCKER_RL_ROOT", "/workspace/3D-RL"))
HOST_RL_ROOT = os.environ.get("PEERJ_HOST_RL_ROOT", "/path/to/3D-RL")

TEMPLATE = RL / "gen_gsam2_sourceindep5_scene0011_00.py"

GEN_DIR = RL / "journal_ivc/generated_gsam2"

SOFT_ROOT = RL / "masks_gdino_sam2/source_indep50_soft10"
HARD_ROOT = RL / "masks_gdino_sam2/source_indep50_hard10"


def make_frame_list(scene: str) -> Path:
    """
    Preserve existing validated frame lists when present.

    For new scenes, choose exactly 10 deterministically and uniformly
    across the available RGB sequence. No labels are consulted.
    """
    out = RL / f"grounded_sam2_{scene}_frames10.txt"

    if out.exists():
        lines = [
            x.strip()
            for x in out.read_text().splitlines()
            if x.strip()
        ]

        if len(lines) == 10 and all(Path(x).exists() for x in lines):
            print(f"[frames] using existing validated list: {out.name}")
            return out

        print(f"[frames] existing list invalid; rebuilding: {out.name}")

    color_dir = RL / "data/frames2d" / scene / "color"

    if not color_dir.is_dir():
        raise RuntimeError(f"missing color directory: {color_dir}")

    frames = sorted(color_dir.glob("*.jpg"))

    if len(frames) < 10:
        frames = sorted(color_dir.glob("*.png"))

    if len(frames) < 10:
        raise RuntimeError(
            f"{scene}: need >=10 RGB frames, found {len(frames)}"
        )

    idx = np.linspace(0, len(frames) - 1, 10)
    idx = np.rint(idx).astype(int)

    # np.linspace may theoretically duplicate positions for tiny sets.
    # We already require >=10; assert to guard protocol.
    if len(set(idx.tolist())) != 10:
        raise RuntimeError(f"{scene}: failed to obtain 10 unique frames")

    chosen = [frames[i] for i in idx]

    # Generator runs inside Docker, therefore store Docker-visible paths.
    lines = [
        str(p).replace(HOST_RL_ROOT, str(RL))
        for p in chosen
    ]

    out.write_text("\n".join(lines) + "\n")

    print(f"[frames] created {out.name}")
    for x in lines:
        print("        ", x)

    return out


def already_complete(scene: str) -> bool:
    soft = SOFT_ROOT / scene
    hard = HARD_ROOT / scene

    if not soft.is_dir() or not hard.is_dir():
        return False

    ns = len(list(soft.glob("*.npz")))
    nh = len(list(hard.glob("*.npz")))

    # Protocol is exactly 10 selected frames.
    return ns == 10 and nh == 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    scene = args.scene.strip()

    if not scene.startswith("scene"):
        raise SystemExit(f"invalid scene id: {scene}")

    if not TEMPLATE.exists():
        raise SystemExit(f"missing validated template: {TEMPLATE}")

    make_frame_list(scene)

    if already_complete(scene) and not args.force:
        print(f"[skip] {scene}: already complete (10 soft + 10 hard)")
        return

    GEN_DIR.mkdir(parents=True, exist_ok=True)

    src = TEMPLATE.read_text()

    # Exact validated implementation; parameterize scene only.
    src = src.replace("scene0011_00", scene)

    # Keep new scale experiment completely separate from frozen five-scene data.
    src = src.replace(
        "source_indep5_soft10",
        "source_indep50_soft10",
    )

    src = src.replace(
        "source_indep5_hard10",
        "source_indep50_hard10",
    )

    dst = GEN_DIR / f"gen_{scene}.py"
    dst.write_text(src)

    print("=" * 80)
    print("GSAM2 SCALE-50")
    print("scene :", scene)
    print("script:", dst)
    print("=" * 80)

    subprocess.run(
        [sys.executable, str(dst)],
        cwd="/workspace/Grounded-SAM-2",
        check=True,
    )

    if not already_complete(scene):
        raise RuntimeError(
            f"{scene}: generation returned but 10/10 outputs were not produced"
        )

    print(f"[PASS] {scene}: 10 soft + 10 hard frames")


if __name__ == "__main__":
    main()
