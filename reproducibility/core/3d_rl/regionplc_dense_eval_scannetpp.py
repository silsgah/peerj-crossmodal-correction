"""
STEP 1 (ScanNet++): RegionPLC DENSE-ONLY eval on the ScanNet++ GFS-PCS split (12 base / 18 novel).

Training-free. This is the ScanNet++ sibling of regionplc_dense_eval.py and is byte-for-byte the
same inference loop; only the class metadata, the GT field, and the raw-id name table change:
  scannet200_constants -> preprocessing/scannetpp/metadata/semantic_benchmark/top100
  CLASS_LABELS_200     -> CLASS_LABELS_100        (raw GT id space, 0..99)
  segment200.npy       -> segment.npy             (per-scene GT asset, first channel)
  novel = [c in CLASS_LABELS_BASE_NOVEL not in CLASS_LABELS_BASE]   (30 - 12 = 18)

The 3D-VLM weight is REUSED: RegionPLC's annotation-free sparseunet32_636.pth is open-vocab
(caption-trained, CLIP-aligned features) and is classified by the text embeddings of whatever
class names we pass. The same weight gave the ScanNet200 dense floor to <0.1pp of GFS-VL; here we
just hand it the 30 ScanNet++ eval names. No ScanNet++-specific weight exists or is needed. The PLA
zero-shot cfg yaml is likewise reused: its DATA_PROCESSOR (voxel_scale / rgb_norm / min spatial
scale) is dataset-agnostic and CLASS_NAMES + the text head are overridden at build time.

This is the FIRST ScanNet++ milestone (mirrors M1): it (a) validates ScanNet++ data + plumbing and
(b) gives the training-free dense floor to compare against GFS-VL's reported RegionPLC ScanNet++
zero-shot baseline before we add the SAM3 sparse branch.

UNTESTED until ScanNetpp.tar.gz is downloaded; expect a first-run debug pass. The likely friction
points are (1) the extracted val dir name (val vs a split-named dir -- `ls` it first), and (2) the
segment.npy dtype/shape (the loader below takes channel 0 if it is 2-D, else uses it flat).

Run (cloudspace env, after download + extract):
  python regionplc_dense_eval_scannetpp.py \
    --gfsvl_dir /teamspace/studios/this_studio/VisualPromptGFSS/cgs3d/GFS-VL \
    --data_root /teamspace/studios/this_studio/VisualPromptGFSS/cgs3d/GFS-VL/data/ScanNetpp/val \
    --vlm_weight /teamspace/studios/this_studio/VisualPromptGFSS/cgs3d/GFS-VL/pretrain_weights/3d_vlm_weight/sparseunet32_636.pth \
    --max_scenes 20
"""
import os, sys, glob, argparse
import numpy as np
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='ScanNet++ val dir (per-scene subdirs of .npy)')
    p.add_argument('--vlm_weight', required=True, help='sparseunet32_636.pth (reused from ScanNet200)')
    p.add_argument('--max_scenes', type=int, default=0, help='0 = all val scenes')
    return p.parse_args()


def build_vlm(gfsvl_dir, class_names, vlm_weight):
    """Mirror GFS_VL_Trainer.build_zero_shot_model (train.py:342). Identical to the ScanNet200
    path: the open-vocab VLM is vocabulary-agnostic, classified by the text embeddings below."""
    sys.path.insert(0, gfsvl_dir)
    sys.path.insert(0, os.path.join(gfsvl_dir, 'pointcept/models/PLA'))
    from pcseg.config import cfg, cfg_from_yaml_file, cfg_from_list
    from pointcept.models.PLA.pcseg.models.text_networks import load_text_embedding_from_encoder
    from pointcept.models.PLA.pcseg.models import build_vision_network, build_text_network

    os.chdir(gfsvl_dir)
    cfg_file = "./pointcept/models/PLA/tools/cfgs/scannet200_models/zs/spconv_clip_caption_openscene.yaml"
    vlm_cfg = cfg_from_yaml_file(cfg_file, cfg)
    cfg.CLASS_NAMES = list(class_names)
    cfg_from_list(["TEXT_ENCODER.EXTRACT_EMBED", True], cfg)

    import logging
    logger = logging.getLogger('regionplc_pp')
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
    """Mirror construct_3D_vlm_input (train.py:773) for a single scene. Dataset-agnostic."""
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


def load_segment(path):
    """ScanNet++ GT asset. The dataset code takes channel 0 of a 2-D segment array
    (scannetpp.py: `segment[:, 0]`); fall back to a flat array if 1-D."""
    s = np.load(path)
    s = s[:, 0] if s.ndim == 2 else s.reshape(-1)
    return s.astype(np.int64)


def grid_dedup(coord_np, grid_size):
    """One representative point per `grid_size` voxel (GFS-VL eval voxelization). Returns
    (idx_first, inverse): idx_first selects the voxel reps to feed the VLM; inverse maps every
    original point to its voxel so per-voxel predictions broadcast back to full resolution.
    ScanNet++ scenes reach ~3.3M points; the per-point head (N x 512) OOMs a 15GB GPU at full
    res, so we score voxel reps (~1M) and broadcast -- the labels map to points this way anyway."""
    gc = np.floor(coord_np / grid_size).astype(np.int64)
    gc -= gc.min(0)
    gc_view = np.ascontiguousarray(gc).view(
        np.dtype((np.void, gc.dtype.itemsize * gc.shape[1])))
    _, idx_first, inverse = np.unique(gc_view, return_index=True, return_inverse=True)
    return idx_first, inverse.reshape(-1)


def run_scene(vlm, vlm_cfg, coord_np, color_np, grid_size):
    """Voxel-dedup -> VLM forward on reps -> broadcast preds to all points. Frees GPU after."""
    idx_first, inverse = grid_dedup(coord_np, grid_size)
    coord = torch.from_numpy(coord_np[idx_first]).cuda()
    color = torch.from_numpy(color_np[idx_first]).cuda()
    try:
        with torch.no_grad():
            d = construct_input(coord, color, vlm_cfg)
            vlm(d)
            pred_v = vlm.task_head.forward_ret_dict["seg_preds"].cpu().numpy().reshape(-1)
    finally:
        del coord, color
        torch.cuda.empty_cache()
    return pred_v[inverse], len(idx_first)


def main():
    args = parse_args()
    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark"))
    import top100 as C
    base = list(C.CLASS_LABELS_BASE)                       # 12
    base_novel = list(C.CLASS_LABELS_BASE_NOVEL)           # 30
    novel = [c for c in base_novel if c not in set(base)]  # 18
    eval_names = base + novel                              # 30 classes; 0..11 base, 12..29 novel
    name_to_eval = {n: i for i, n in enumerate(eval_names)}
    BASE_IDX = list(range(len(base)))
    NOVEL_IDX = list(range(len(base), len(eval_names)))

    # map raw CLASS_LABELS_100 id (the segment.npy id space) -> eval index (or -1 ignore)
    names100 = list(C.CLASS_LABELS_100)                    # length 100, indexed by segment id
    raw_to_eval = np.full(len(names100), -1, dtype=np.int64)
    for raw_id, nm in enumerate(names100):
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
        seg = load_segment(os.path.join(sc, 'segment.npy'))
        for apply_z in (True, False):
            mn, mx = coord_np.min(0), coord_np.max(0)
            shift = np.array([(mn[0]+mx[0])/2, (mn[1]+mx[1])/2, mn[2] if apply_z else 0.0], np.float32)
            coord_np = coord_np - shift
        color_np = color_np / 127.5 - 1.0                       # NormalizeColor -> [-1,1]
        # Voxel-dedup at the model's native voxel size (1/voxel_scale), broadcasting preds back.
        # On OOM (the largest ScanNet++ scenes), retry at a coarser grid; skip if still failing.
        base_grid = 1.0 / float(vlm_cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale)
        pred = None
        for grid in (base_grid, base_grid * 2, base_grid * 4):
            try:
                pred, nrep = run_scene(vlm, vlm_cfg, coord_np, color_np, grid)
                if grid != base_grid:
                    print(f"  [oom-retry] {os.path.basename(sc)}: grid {grid:.3f} -> {nrep} reps")
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
        if pred is None:
            print(f"  [skip] {os.path.basename(sc)}: OOM even at coarsest grid"); continue
        gt_eval = np.where((seg >= 0) & (seg < len(names100)),
                           raw_to_eval[np.clip(seg, 0, len(names100) - 1)], -1)
        valid = gt_eval >= 0
        acc.add(pred.astype(np.int64), gt_eval, valid)
        if (si + 1) % 20 == 0 or si + 1 == len(scenes):
            b, n = acc.miou(BASE_IDX), acc.miou(NOVEL_IDX)
            hm = 2 * b * n / (b + n) if (b + n) > 0 else 0.0
            print(f"  {si+1}/{len(scenes)}  base {b:.2f} | novel {n:.2f} | HM {hm:.2f}")

    b, n = acc.miou(BASE_IDX), acc.miou(NOVEL_IDX)
    hm = 2 * b * n / (b + n) if (b + n) > 0 else 0.0
    print(f"\n=== RegionPLC DENSE-ONLY (ScanNet++ GFS-PCS, training-free) ===")
    print(f"  base {b:.2f} | novel {n:.2f} | HM {hm:.2f}   over {len(scenes)} scenes")


if __name__ == '__main__':
    main()
