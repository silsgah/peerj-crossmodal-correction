#!/usr/bin/env python3

import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_convert, box_iou

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

from grounding_dino.groundingdino.util.inference import (
    load_model,
    load_image,
)
from grounding_dino.groundingdino.util.vl_utils import (
    build_captions_and_token_span,
    create_positive_map_from_span,
)

GSAM = Path("/workspace/Grounded-SAM-2")
RL = Path("/workspace/3D-RL")

FRAME_LIST = RL / "grounded_sam2_scene0011_00_frames10.txt"
MANIFEST = RL / "gdino_scannet200_chunks.json"

SOFT_ROOT = (
    RL / "masks_gdino_sam2/"
    "source_indep5_soft10/scene0011_00"
)

HARD_ROOT = (
    RL / "masks_gdino_sam2/"
    "source_indep5_hard10/scene0011_00"
)

SAM2_CKPT = GSAM / "checkpoints/sam2.1_hiera_large.pt"
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

GDINO_CFG = (
    GSAM / "grounding_dino/groundingdino/config/"
    "GroundingDINO_SwinT_OGC.py"
)

GDINO_CKPT = (
    GSAM / "gdino_checkpoints/"
    "groundingdino_swint_ogc.pth"
)

PROPOSAL_THRESHOLD = 0.35
CLUSTER_IOU = 0.90
SAM2_BATCH = 32


def main():

    SOFT_ROOT.mkdir(parents=True, exist_ok=True)
    HARD_ROOT.mkdir(parents=True, exist_ok=True)

    frames = [
        Path(x.strip())
        for x in FRAME_LIST.read_text().splitlines()
        if x.strip()
    ]

    assert len(frames) == 10

    manifest = json.loads(MANIFEST.read_text())
    chunks = manifest["chunks"]

    ids_all = [
        int(x["id"])
        for ch in chunks
        for x in ch["concepts"]
    ]

    assert ids_all == list(range(200))

    device = "cuda"

    print("=" * 82)
    print(" FULL200 GROUNDED-SAM2 SOFT/HARD MATCHED GENERATOR")
    print("=" * 82)
    print("frames             :", len(frames))
    print("chunks             :", len(chunks))
    print("proposal threshold :", PROPOSAL_THRESHOLD)
    print("cluster IoU        :", CLUSTER_IOU)
    print("GPU                :", torch.cuda.get_device_name(0))

    torch.cuda.reset_peak_memory_stats()

    print("\n[setup] Loading SAM2...")
    t0 = time.time()

    sam2_model = build_sam2(
        SAM2_CFG,
        str(SAM2_CKPT),
        device=device,
    )

    sam2 = SAM2ImagePredictor(sam2_model)

    print(f"        {time.time()-t0:.2f}s")

    print("[setup] Loading GroundingDINO...")
    t0 = time.time()

    gdino = load_model(
        model_config_path=str(GDINO_CFG),
        model_checkpoint_path=str(GDINO_CKPT),
        device=device,
    ).to(device)

    print(f"        {time.time()-t0:.2f}s")

    total_gdino = 0.0
    total_sam2 = 0.0
    total_raw = 0
    total_clusters = 0

    frame_stats = []

    for fi, image_path in enumerate(frames, 1):

        stem = image_path.stem

        print(
            f"\n[{fi:02d}/10] {image_path.name}"
        )

        image_source, image_tensor = load_image(
            str(image_path)
        )

        H, W = image_source.shape[:2]

        proposals = []

        # ============================================================
        # GroundingDINO chunks
        # ============================================================

        for ch in chunks:

            chunk_id = int(ch["chunk_id"])
            concepts = ch["concepts"]

            ids = [int(x["id"]) for x in concepts]
            names = [x["name"] for x in concepts]

            caption, cat2span = build_captions_and_token_span(
                names,
                force_lowercase=True,
            )

            spans = [
                cat2span[name]
                for name in names
            ]

            positive_map = create_positive_map_from_span(
                gdino.tokenizer(caption),
                token_span=spans,
            ).to(device)

            t0 = time.time()

            with torch.no_grad():

                output = gdino(
                    image_tensor[None].to(device),
                    captions=[caption],
                )

                logits = (
                    output["pred_logits"][0]
                    .sigmoid()
                )

                boxes = output["pred_boxes"][0]

                # [C_chunk, Q]
                chunk_scores = (
                    positive_map
                    @ logits.T
                )

                proposal_scores = (
                    chunk_scores.max(dim=0).values
                )

                keep = (
                    proposal_scores
                    > PROPOSAL_THRESHOLD
                )

            total_gdino += time.time() - t0

            qids = torch.where(keep)[0]

            if len(qids) == 0:
                continue

            scale = torch.tensor(
                [W, H, W, H],
                dtype=boxes.dtype,
                device=boxes.device,
            )

            for q in qids.tolist():

                box = box_convert(
                    boxes[q:q+1] * scale,
                    in_fmt="cxcywh",
                    out_fmt="xyxy",
                )[0].detach().cpu()

                semantic = np.zeros(
                    200,
                    dtype=np.float32,
                )

                local = (
                    chunk_scores[:, q]
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )

                semantic[
                    np.asarray(ids, dtype=np.int64)
                ] = local

                proposals.append({
                    "box": box,
                    "score":
                        float(proposal_scores[q]),
                    "semantic": semantic,
                    "chunk": chunk_id,
                })

        raw_n = len(proposals)
        total_raw += raw_n

        if raw_n == 0:

            print("    no proposals")
            continue

        # ============================================================
        # Spatial proposal clustering
        #
        # Near-identical proposals are merged rather than discarded.
        # Semantic vectors are combined by per-class maximum.
        # ============================================================

        boxes_all = torch.stack(
            [p["box"] for p in proposals]
        )

        order = sorted(
            range(raw_n),
            key=lambda i: proposals[i]["score"],
            reverse=True,
        )

        assigned = set()
        clusters = []

        for i in order:

            if i in assigned:
                continue

            members = [i]
            assigned.add(i)

            remaining = [
                j for j in order
                if j not in assigned
            ]

            if remaining:

                overlaps = box_iou(
                    boxes_all[i:i+1],
                    boxes_all[remaining],
                )[0]

                for j, ov in zip(
                    remaining,
                    overlaps.tolist(),
                ):
                    if ov >= CLUSTER_IOU:
                        members.append(j)
                        assigned.add(j)

            rep = max(
                members,
                key=lambda j:
                    proposals[j]["score"],
            )

            semantic = np.maximum.reduce(
                [
                    proposals[j]["semantic"]
                    for j in members
                ]
            )

            clusters.append({
                "members": members,
                "box": proposals[rep]["box"],
                "proposal_score":
                    proposals[rep]["score"],
                "semantic": semantic,
            })

        total_clusters += len(clusters)

        print(
            f"    proposals={raw_n:3d} "
            f"clusters={len(clusters):3d}"
        )

        # ============================================================
        # SAM2 — ONE spatial mask per cluster.
        # ============================================================

        sam2.set_image(image_source)

        masks = []

        for start in range(
            0,
            len(clusters),
            SAM2_BATCH,
        ):

            batch = clusters[
                start:start + SAM2_BATCH
            ]

            b = np.stack(
                [
                    x["box"].numpy()
                    for x in batch
                ]
            ).astype(np.float32)

            t0 = time.time()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
            ):

                m, _, _ = sam2.predict(
                    point_coords=None,
                    point_labels=None,
                    box=b,
                    multimask_output=False,
                )

            total_sam2 += (
                time.time() - t0
            )

            if m.ndim == 4:
                m = m.squeeze(1)

            masks.extend(
                [x.astype(bool) for x in m]
            )

        assert len(masks) == len(clusters)

        # ============================================================
        # Rich SOFT representation
        # ============================================================

        soft_semantics = np.stack(
            [x["semantic"] for x in clusters]
        ).astype(np.float32)

        hard_ids = np.argmax(
            soft_semantics,
            axis=1,
        ).astype(np.int16)

        proposal_scores = np.asarray(
            [
                x["proposal_score"]
                for x in clusters
            ],
            dtype=np.float32,
        )

        boxes_np = np.stack(
            [
                x["box"].numpy()
                for x in clusters
            ]
        ).astype(np.float32)

        packed_cluster_masks = np.asarray(
            [
                np.packbits(m.reshape(-1))
                for m in masks
            ],
            dtype=np.uint8,
        )

        np.savez_compressed(
            SOFT_ROOT / f"{stem}.npz",
            masks=packed_cluster_masks,
            semantic_scores=soft_semantics,
            hard_ids=hard_ids,
            boxes_xyxy=boxes_np,
            proposal_scores=proposal_scores,
            H=np.int64(H),
            W=np.int64(W),
        )

        # ============================================================
        # Hard argmax SAM3-compatible control.
        #
        # Multiple spatial clusters with same winning class are UNIONED
        # exactly like the per-concept SAM3 representation.
        # ============================================================

        hard_concepts = []
        hard_masks = []
        hard_scores = []

        for cid in sorted(
            np.unique(hard_ids).tolist()
        ):

            idx = np.where(
                hard_ids == cid
            )[0]

            union = np.any(
                np.stack(
                    [masks[i] for i in idx]
                ),
                axis=0,
            )

            hard_concepts.append(cid)

            hard_masks.append(
                np.packbits(
                    union.reshape(-1)
                )
            )

            hard_scores.append(
                float(
                    proposal_scores[idx].max()
                )
            )

        np.savez_compressed(
            HARD_ROOT / f"{stem}.npz",
            concept_ids=np.asarray(
                hard_concepts,
                dtype=np.int16,
            ),
            masks=np.asarray(
                hard_masks,
                dtype=np.uint8,
            ),
            scores=np.asarray(
                hard_scores,
                dtype=np.float32,
            ),
            H=np.int64(H),
            W=np.int64(W),
        )

        # Diagnostics
        top_ids = [
            int(x)
            for x in hard_ids
        ]

        frame_stats.append({
            "frame": stem,
            "raw_proposals": raw_n,
            "clusters": len(clusters),
            "hard_concepts":
                len(set(top_ids)),
        })

        print(
            f"    hard concepts="
            f"{len(set(top_ids)):3d}"
        )

    summary = {
        "frames": len(frames),
        "proposal_threshold":
            PROPOSAL_THRESHOLD,
        "cluster_iou":
            CLUSTER_IOU,
        "total_raw_proposals":
            total_raw,
        "total_clusters":
            total_clusters,
        "mean_raw_per_frame":
            total_raw / len(frames),
        "mean_clusters_per_frame":
            total_clusters / len(frames),
        "gdino_seconds":
            total_gdino,
        "sam2_seconds":
            total_sam2,
        "peak_vram_gb":
            torch.cuda.max_memory_allocated()
            / (1024 ** 3),
        "frame_stats":
            frame_stats,
    }

    summary_path = (
        SOFT_ROOT.parent
        / "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\n" + "=" * 82)
    print(" FULL200 SOFT/HARD 10-FRAME COMPLETE")
    print("=" * 82)

    print("frames                :", len(frames))
    print("raw proposals total   :", total_raw)
    print("spatial clusters total:", total_clusters)
    print(
        "mean raw/frame        :",
        f"{summary['mean_raw_per_frame']:.2f}"
    )
    print(
        "mean clusters/frame   :",
        f"{summary['mean_clusters_per_frame']:.2f}"
    )
    print(
        "GroundingDINO time    :",
        f"{total_gdino:.2f}s"
    )
    print(
        "SAM2 time             :",
        f"{total_sam2:.2f}s"
    )
    print(
        "Peak VRAM             :",
        f"{summary['peak_vram_gb']:.2f} GB"
    )

    print("\nPER FRAME")

    for x in frame_stats:
        print(
            f'{x["frame"]}: '
            f'raw={x["raw_proposals"]:3d} '
            f'clusters={x["clusters"]:3d} '
            f'hard_classes={x["hard_concepts"]:3d}'
        )

    print("\nSOFT:", SOFT_ROOT)
    print("HARD:", HARD_ROOT)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
