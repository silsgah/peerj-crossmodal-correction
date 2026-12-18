"""
M2 Stage 2: training-free SAM3 sparse branch lifted onto GFS-VL point clouds, naive-fused
over the RegionPLC dense branch, evaluated on the ScanNet200 GFSS split (12 base / 45 novel).

This is the CONTRIBUTION step. Dense (RegionPLC) is the shared frozen backbone (M1); the SAM3
sparse branch + naive fusion is ours and must push novel mIoU ABOVE the dense-only 19.70.

Pipeline per scene:
  dense  : RegionPLC seg_preds per point        (reuse build_vlm/construct_input from M1)
  sparse : for each posed RGB frame, project the RAW-frame points into the image, read the
           precomputed SAM3 novel-id PNG at that pixel, accumulate per-point per-novel votes.
           sparse_score = (#views voting novel-c) / (#views the point was seen). Argmax over c.
  fuse   : naive -- where best sparse_score >= --vote_thresh, overwrite dense with that novel.
  eval   : base/novel/HM for DENSE vs FUSED (so we see the sparse branch's delta directly).

Coordinate frame: GFS-VL coord.npy is the RAW ScanNet mesh frame (axis-align is commented out
in preprocess_scannet.py), the SAME frame as the .sens cam->world poses -> project directly.

Requires (Stage 0 + Stage 1 done): for each scene under --frames_root/<scene>/:
  color/<f>.jpg, pose/<f>.txt (cam->world 4x4), intrinsic/intrinsic_color.txt (4x4),
  sam3_labels/<f>.png (uint8/16 per-pixel novel EVAL-index, 0 = none).

Run (cloudspace):
  python sam3_lift_eval.py --gfsvl_dir .../GFS-VL --data_root .../ScanNet200/val \
    --vlm_weight .../sparseunet32_636.pth --frames_root .../frames2d \
    --scenes scene0011_00,scene0015_00 --vote_thresh 0.15
"""
import os, sys, glob, time, argparse
import numpy as np
import torch

# reuse the validated M1 components
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regionplc_dense_eval import build_vlm, construct_input, IoU


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='ScanNet200 val dir (coord/color/segment200 .npy per scene)')
    p.add_argument('--vlm_weight', required=True)
    p.add_argument('--frames_root', required=True, help='dir with <scene>/{color,pose,intrinsic,sam3_labels}')
    p.add_argument('--scenes', default='', help='comma-separated scene ids; empty = all under frames_root')
    p.add_argument('--vote_thresh', type=float, default=0.15, help='min multi-view novel agreement to overwrite dense')
    p.add_argument('--min_views', type=int, default=1, help='min views a point must be seen to use its sparse vote')
    p.add_argument('--bootstrap', type=int, default=0,
                   help='if >0, paired-bootstrap CI for the novel-mIoU gain at --tau_report (e.g. 10000)')
    p.add_argument('--tau_report', type=float, default=0.5,
                   help='pre-committed consensus threshold the bootstrap/timing report at (ScanNet200: 0.5)')
    return p.parse_args()


def load_K(intrinsic_path):
    M = np.loadtxt(intrinsic_path).astype(np.float64)
    return M[:3, :3]


def dense_predict(vlm, vlm_cfg, coord_centered, color_norm):
    """RegionPLC dense per-point (eval-index prediction, softmax confidence).
    Confidence = max softmax prob over the valid classes; used for uncertainty-aware fusion."""
    with torch.no_grad():
        d = construct_input(torch.from_numpy(coord_centered).cuda(),
                            torch.from_numpy(color_norm).cuda(), vlm_cfg)
        vlm(d)
        scores = vlm.task_head.forward_ret_dict["seg_scores"].float()   # [N,57], -1e6 on invalid
        prob = torch.softmax(scores, dim=-1)
        conf, preds = prob.max(dim=-1)
        return preds.cpu().numpy().reshape(-1), conf.cpu().numpy().reshape(-1)


def center_color(coord_np, color_np):
    """GFS-VL val transforms used by the VLM (CenterShift z then no-z; NormalizeColor)."""
    c = coord_np.copy()
    for apply_z in (True, False):
        mn, mx = c.min(0), c.max(0)
        c = c - np.array([(mn[0]+mx[0])/2, (mn[1]+mx[1])/2, mn[2] if apply_z else 0.0], np.float32)
    return c, (color_np / 127.5 - 1.0)


def lift_sparse(coord_raw, scene_frames, novel_eval_ids, min_views, frame_stride=1):
    """Project raw-frame points into each posed view, vote SAM3 novel ids. Returns
    (best_score[N], best_eval[N]) where best_eval is the winning novel eval-index (or -1).
    frame_stride>1 uniformly subsamples the posed frames (budget ablation); 1 = all frames
    (default, the validated headline behavior)."""
    N = coord_raw.shape[0]
    P = len(novel_eval_ids)
    eid_to_col = {e: j for j, e in enumerate(novel_eval_ids)}
    votes = np.zeros((N, P), np.float32)
    seen = np.zeros(N, np.float32)
    hom = np.concatenate([coord_raw, np.ones((N, 1), np.float32)], 1).T   # 4xN

    pose_dir = os.path.join(scene_frames, 'pose')
    sam_dir = os.path.join(scene_frames, 'sam3_labels')
    intr_path = os.path.join(scene_frames, 'intrinsic', 'intrinsic_color.txt')
    # Degrade gracefully: a scene with no posed views (missing intrinsic/pose) contributes
    # zero SAM3 votes -> fusion falls back to dense-only for it, instead of crashing the run.
    if not (os.path.isfile(intr_path) and os.path.isdir(pose_dir)):
        print(f"  [warn] {scene_frames}: missing intrinsic/pose -> dense-only for this scene")
        return np.zeros(N, np.float32), np.full(N, -1, np.int64)
    K = load_K(intr_path)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    for png in sorted(glob.glob(os.path.join(sam_dir, '*.png')))[::frame_stride]:
        name = os.path.splitext(os.path.basename(png))[0]
        pose_file = os.path.join(pose_dir, f'{name}.txt')
        if not os.path.isfile(pose_file):
            continue
        pose = np.loadtxt(pose_file).astype(np.float64)
        if not np.isfinite(pose).all():
            continue
        from PIL import Image
        lab = np.array(Image.open(png)).astype(np.int64)            # HxW eval-index, 0=none
        H, W = lab.shape
        cam = (np.linalg.inv(pose) @ hom).T[:, :3]                  # Nx3
        z = cam[:, 2]
        u = (fx * cam[:, 0] / z + cx).round().astype(np.int64)
        v = (fy * cam[:, 1] / z + cy).round().astype(np.int64)
        valid = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        seen += valid
        idx = np.where(valid)[0]
        e = lab[v[idx], u[idx]]                                     # eval-index at pixel
        for k, ei in enumerate(idx):
            if e[k] > 0 and e[k] in eid_to_col:
                votes[ei, eid_to_col[e[k]]] += 1
    seen = np.maximum(seen, 1.0)
    score = votes / seen[:, None]
    best_col = score.argmax(1)
    best_score = score[np.arange(N), best_col]
    best_eval = np.array(novel_eval_ids)[best_col]
    best_eval[(best_score <= 0) | (seen < min_views)] = -1
    return best_score, best_eval


def main():
    args = parse_args()
    # ---- class setup (mirror M1) ----
    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannet/meta_data"))
    import scannet200_constants as C
    base = list(C.CLASS_LABELS_BASE)
    novel = [c for c in C.CLASS_LABELS_BASE_NOVEL if c not in set(base)]
    eval_names = base + novel
    name_to_eval = {n: i for i, n in enumerate(eval_names)}
    BASE_IDX = list(range(len(base)))
    NOVEL_IDX = list(range(len(base), len(eval_names)))
    novel_eval_ids = list(NOVEL_IDX)                                # eval indices of novel classes
    names200 = list(C.CLASS_LABELS_200)
    raw_to_eval = np.full(len(names200), -1, np.int64)
    for rid, nm in enumerate(names200):
        if nm in name_to_eval:
            raw_to_eval[rid] = name_to_eval[nm]

    vlm, vlm_cfg = build_vlm(args.gfsvl_dir, eval_names, args.vlm_weight)

    scenes = [s for s in args.scenes.split(',') if s] or \
             [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.frames_root, '*')))]
    print(f"[run] {len(scenes)} scenes")

    # Expensive part (RegionPLC forward + projection) runs ONCE per scene; cache per-point
    # tensors so the (vote_thresh x dense_conf) fusion sweep at the end is pure-numpy cheap.
    cache = []
    dense_t = lift_t = 0.0                                       # for the runtime table
    for si, scene in enumerate(scenes):
        sc = os.path.join(args.data_root, scene)
        sf = os.path.join(args.frames_root, scene)
        if not (os.path.isdir(sc) and os.path.isdir(os.path.join(sf, 'sam3_labels'))):
            print(f"  [skip {scene}] missing pointcloud or sam3_labels"); continue
        coord_raw = np.load(os.path.join(sc, 'coord.npy')).astype(np.float32)
        color_np = np.load(os.path.join(sc, 'color.npy')).astype(np.float32)
        seg200 = np.load(os.path.join(sc, 'segment200.npy')).reshape(-1).astype(np.int64)

        coord_c, color_n = center_color(coord_raw, color_np)
        t0 = time.time(); dense, conf = dense_predict(vlm, vlm_cfg, coord_c, color_n); dense_t += time.time() - t0
        t0 = time.time(); best_score, best_eval = lift_sparse(coord_raw, sf, novel_eval_ids, args.min_views); lift_t += time.time() - t0
        gt = np.where((seg200 >= 0) & (seg200 < len(names200)),
                      raw_to_eval[np.clip(seg200, 0, len(names200)-1)], -1)
        cache.append(dict(dense=dense, conf=conf, best_score=best_score,
                          best_eval=best_eval, gt=gt, valid=gt >= 0))
        print(f"  [{si+1}/{len(scenes)}] {scene}: {len(dense)} pts, dense_conf med {np.median(conf):.2f}")

    def hm(b, n): return 2*b*n/(b+n) if (b+n) > 0 else 0.0

    # dense-only baseline
    accd = IoU(len(eval_names))
    for s in cache: accd.add(s['dense'], s['gt'], s['valid'])
    bd, nd = accd.miou(BASE_IDX), accd.miou(NOVEL_IDX)
    print(f"\n=== M2: UNCERTAINTY-AWARE FUSION (training-free) ===")
    print(f"  D) dense (RegionPLC)          base {bd:.2f} | novel {nd:.2f} | HM {hm(bd,nd):.2f}")

    # sweep: override dense with SAM3 novel iff sparse agreement >= vt AND dense unconfident (<= dc).
    # dc=1.01 reproduces NAIVE fusion (no dense gate) as a reference row.
    VT = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    DC = [0.50, 0.90, 1.01]   # dense-conf gate kept as an ablation: it does ~nothing vs naive
    best = None
    for dc in DC:
        for vt in VT:
            acc = IoU(len(eval_names))
            for s in cache:
                fused = s['dense'].copy()
                take = (s['best_score'] >= vt) & (s['conf'] <= dc)
                fused[take] = s['best_eval'][take]
                acc.add(fused, s['gt'], s['valid'])
            b, n = acc.miou(BASE_IDX), acc.miou(NOVEL_IDX)
            tag = "NAIVE " if dc >= 1.0 else "gated "
            print(f"  {tag}vt={vt} conf<= {dc:<4}  base {b:.2f} | novel {n:.2f} | HM {hm(b,n):.2f}"
                  f"  (base {b-bd:+.2f}, novel {n-nd:+.2f})")
            if best is None or hm(b, n) > best[0]:
                best = (hm(b, n), b, n, vt, dc)
    print(f"\n  BEST: HM {best[0]:.2f} (base {best[1]:.2f}/novel {best[2]:.2f}) at vt={best[3]} conf<={best[4]}")
    print(f"  >>> wins iff it beats dense HM {hm(bd,nd):.2f} by lifting novel WITHOUT wrecking base.")

    ns = max(len(cache), 1)
    print(f"\n=== RUNTIME (per scene, {ns} scenes) ===")
    print(f"  RegionPLC dense forward   {dense_t/ns:6.2f} s/scene")
    print(f"  projection + consensus    {lift_t/ns:6.2f} s/scene   (SAM3 inference timed in gen_sam3_pc_masks)")

    if args.bootstrap:
        from boot_ci import paired_bootstrap_novel
        dlt, lo, hi = paired_bootstrap_novel(cache, NOVEL_IDX, args.tau_report, args.bootstrap)
        print(f"\n=== PAIRED BOOTSTRAP novel mIoU (tau={args.tau_report}, {ns} scenes, {args.bootstrap} resamples) ===")
        print(f"  delta novel mIoU = {dlt:+.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == '__main__':
    main()
