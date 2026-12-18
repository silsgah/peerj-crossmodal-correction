"""
M1: RegionPLC DENSE-ONLY eval on the ScanNet200 GFSS split (12 base / 45 novel).

Training-free. Replicates GFS-VL's build_zero_shot_model + construct_3D_vlm_input
(pointcept/engines/train.py:342-455,773-848) as a standalone inference loop, then
computes base/novel/HM mIoU on the 57 evaluated classes (the other 143 are ignored).

This is the FIRST milestone of the point-cloud pivot: it (a) validates the env + data +
weights plumbing and (b) gives the dense floor to compare against GFS-VL's reported
RegionPLC baseline before we add the SAM3 sparse branch.

UNTESTED until ScanNet200.tar.gz + sparseunet32_636.pth are downloaded; expect a first-run
debug pass (spconv input format / v2p_map / voxel cfg keys are the likely friction points).

Run (cloudspace env, after download):
  python regionplc_dense_eval.py \
    --gfsvl_dir /teamspace/studios/this_studio/VisualPromptGFSS/cgs3d/GFS-VL \
    --data_root /teamspace/studios/this_studio/VisualPromptGFSS/cgs3d/GFS-VL/data/ScanNet200/val \
    --vlm_weight /teamspace/studios/this_studio/VisualPromptGFSS/cgs3d/GFS-VL/pretrain_weights/3d_vlm_weight/sparseunet32_636.pth \
    --max_scenes 20
"""
import os, sys, glob, argparse
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='ScanNet200 val dir (per-scene subdirs of .npy)')
    p.add_argument('--vlm_weight', required=True, help='sparseunet32_636.pth')
    p.add_argument('--max_scenes', type=int, default=0, help='0 = all val scenes')
    return p.parse_args()


def build_vlm(gfsvl_dir, class_names, vlm_weight):
    """Mirror GFS_VL_Trainer.build_zero_shot_model (train.py:342)."""
    # GFS-VL puts pointcept/models/PLA on sys.path so `pcseg` imports as a top-level pkg
    # (see train.py: `from pcseg.config import cfg, ...`). Mirror that exactly.
    sys.path.insert(0, gfsvl_dir)
    sys.path.insert(0, os.path.join(gfsvl_dir, 'pointcept/models/PLA'))
    from pcseg.config import cfg, cfg_from_yaml_file, cfg_from_list
    from pointcept.models.PLA.pcseg.models.text_networks import load_text_embedding_from_encoder
    from pointcept.models.PLA.pcseg.models import build_vision_network, build_text_network

    # The VLM cfg yaml references a _BASE_ config via a path relative to CWD (GFS-VL runs
    # from its own root). Chdir there so the base resolves; our data/weight paths are absolute.
    os.chdir(gfsvl_dir)
    cfg_file = "./pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"
    vlm_cfg = cfg_from_yaml_file(cfg_file, cfg)
    cfg.CLASS_NAMES = list(class_names)
    cfg_from_list(["TEXT_ENCODER.EXTRACT_EMBED", True], cfg)

    import logging
    logger = logging.getLogger('regionplc')
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler()); logger.setLevel(logging.INFO)
    text_encoder = build_text_network(cfg.TEXT_ENCODER).cuda()
    text_embed = load_text_embedding_from_encoder(cfg.TEXT_ENCODER, text_encoder, logger)
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.CHANNEL = text_embed.shape[1]
    cfg.MODEL.TASK_HEAD.TEXT_EMBED.NUM_CLASS = text_embed.shape[0]
    if cfg.MODEL.get("ADAPTER", False):
        cfg.MODEL.ADAPTER.TEXT_DIM = text_embed.shape[1]

    vlm = build_vision_network(model_cfg=cfg.MODEL, num_class=cfg.CLASS_NAMES, dataset=cfg.DATA_CONFIG)
    vlm.load_params_from_file(filename=vlm_weight, logger=logger, epoch_id=None, to_cpu=False)
    vlm.task_head.set_cls_head_with_text_embed(text_embed)
    vlm.cuda().eval()
    for prm in vlm.parameters():
        prm.requires_grad = False
    return vlm, vlm_cfg


def construct_input(coord, color, vlm_cfg):
    """Mirror construct_3D_vlm_input (train.py:773) for a single scene."""
    dp = vlm_cfg.DATA_CONFIG.DATA_PROCESSOR
    xyz = coord
    rgb = color
    if not dp.rgb_norm:
        rgb = (rgb + 1) * 127.5
    d = {"points_xyz": xyz, "rgb": rgb, "pc_count": xyz.shape[0]}
    vs = xyz * dp.voxel_scale
    vs = vs - vs.min(0).values
    feats = None
    if dp.rgb_as_feat:
        feats = rgb
    if dp.xyz_as_feat:
        feats = torch.cat((feats, xyz), 1) if feats is not None else xyz
    d["feats"] = feats
    # single scene: batch idx 0 prepended
    idx_pts = torch.cat([torch.zeros((vs.shape[0], 1), dtype=torch.int64, device=vs.device),
                         vs.to(torch.int64)], dim=-1)
    d["points_xyz_voxel_scale"] = idx_pts
    d["spatial_shape"] = torch.clamp(idx_pts.max(0).values[1:] + 1,
                                     min=vlm_cfg.DATA_CONFIG.MIN_SPATIAL_SCALE)
    d["batch_idxs"] = idx_pts[:, 0].to(torch.int32)
    d["offsets"] = torch.tensor([0, idx_pts.shape[0]], dtype=torch.int32, device=vs.device)
    d["batch_size"] = 1
    return d


class IoU:
    def __init__(self, n): self.inter = np.zeros(n); self.union = np.zeros(n)
    def add(self, pred, gt, valid):
        for c in np.unique(np.concatenate([pred[valid], gt[valid]])):
            if c < 0: continue
            p = (pred == c) & valid; g = (gt == c) & valid
            self.inter[c] += np.logical_and(p, g).sum()
            self.union[c] += np.logical_or(p, g).sum()
    def miou(self, idxs):
        v = [self.inter[i] / self.union[i] for i in idxs if self.union[i] > 0]
        return float(np.mean(v)) * 100 if v else 0.0


def main():
    args = parse_args()
    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannet/meta_data"))
    import scannet200_constants as C
    base = list(C.CLASS_LABELS_BASE)
    base_novel = list(C.CLASS_LABELS_BASE_NOVEL)
    novel = [c for c in base_novel if c not in set(base)]
    eval_names = base + novel                       # 57 classes; index 0..11 base, 12..56 novel
    name_to_eval = {n: i for i, n in enumerate(eval_names)}
    BASE_IDX = list(range(len(base)))
    NOVEL_IDX = list(range(len(base), len(eval_names)))

    # map ScanNet200 raw class id -> eval index (or -1 ignore)
    names200 = list(C.CLASS_LABELS_200)            # length 200, indexed by segment200 id
    raw_to_eval = np.full(len(names200), -1, dtype=np.int64)
    for raw_id, nm in enumerate(names200):
        if nm in name_to_eval:
            raw_to_eval[raw_id] = name_to_eval[nm]

    print(f"[setup] {len(base)} base + {len(novel)} novel = {len(eval_names)} eval classes")
    vlm, vlm_cfg = build_vlm(args.gfsvl_dir, eval_names, args.vlm_weight)

    scenes = sorted(glob.glob(os.path.join(args.data_root, '*')))
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    print(f"[run] {len(scenes)} val scenes")

    acc = IoU(len(eval_names))
    for si, sc in enumerate(scenes):
        coord_np = np.load(os.path.join(sc, 'coord.npy')).astype(np.float32)
        color_np = np.load(os.path.join(sc, 'color.npy')).astype(np.float32)
        seg200 = np.load(os.path.join(sc, 'segment200.npy')).reshape(-1).astype(np.int64)
        # replicate GFS-VL val transforms that affect VLM features (GridSample skipped: the
        # VLM voxelizes internally at the same 0.02m). CenterShift(z) -> CenterShift(no-z).
        for apply_z in (True, False):
            mn, mx = coord_np.min(0), coord_np.max(0)
            shift = np.array([(mn[0]+mx[0])/2, (mn[1]+mx[1])/2, mn[2] if apply_z else 0.0], np.float32)
            coord_np = coord_np - shift
        color_np = color_np / 127.5 - 1.0                       # NormalizeColor -> [-1,1]
        coord = torch.from_numpy(coord_np).cuda()
        color = torch.from_numpy(color_np).cuda()
        with torch.no_grad():
            d = construct_input(coord, color, vlm_cfg)
            vlm(d)
            pred = vlm.task_head.forward_ret_dict["seg_preds"].cpu().numpy().reshape(-1)
        gt_eval = np.where((seg200 >= 0) & (seg200 < len(names200)),
                           raw_to_eval[np.clip(seg200, 0, len(names200) - 1)], -1)
        valid = gt_eval >= 0
        acc.add(pred.astype(np.int64), gt_eval, valid)
        if (si + 1) % 20 == 0 or si + 1 == len(scenes):
            b, n = acc.miou(BASE_IDX), acc.miou(NOVEL_IDX)
            hm = 2 * b * n / (b + n) if (b + n) > 0 else 0.0
            print(f"  {si+1}/{len(scenes)}  base {b:.2f} | novel {n:.2f} | HM {hm:.2f}")

    b, n = acc.miou(BASE_IDX), acc.miou(NOVEL_IDX)
    hm = 2 * b * n / (b + n) if (b + n) > 0 else 0.0
    print(f"\n=== RegionPLC DENSE-ONLY (ScanNet200 GFSS, training-free) ===")
    print(f"  base {b:.2f} | novel {n:.2f} | HM {hm:.2f}   over {len(scenes)} scenes")


if __name__ == '__main__':
    main()
