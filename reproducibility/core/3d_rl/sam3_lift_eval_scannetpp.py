"""
ScanNet++ STEP 2, Stage 2: training-free SAM3 sparse branch lifted onto GFS-VL ScanNet++ point
clouds, naive-fused over the RegionPLC dense branch, evaluated on the ScanNet++ GFS-PCS split
(12 base / 18 novel). ScanNet++ sibling of sam3_lift_eval.py.

Same pipeline as ScanNet200 (dense=RegionPLC frozen, sparse=multi-view SAM3 vote, fuse=naive
overwrite where sparse agreement >= vt). TWO things differ from the ScanNet200 lift:

  1) CLASS METADATA: top100 (mirror regionplc_dense_eval_scannetpp.py) -- 30 eval classes,
     0..11 base / 12..29 novel; GT = segment.npy (channel 0) mapped via CLASS_LABELS_100.
  2) POSED FRAMES: ScanNet++ has NO .sens. Poses + intrinsics come from the DSLR nerfstudio
     transforms (dslr/nerfstudio/transforms_undistorted.json). nerfstudio transform_matrix is
     camera->world in OpenGL axes (x right, y UP, z BACK); we project in OpenCV axes, so
     c2w_opencv = c2w_opengl @ diag(1,-1,-1,1) -- EXACTLY the convention scannetpp_align_probe.py
     verified aligns to the mesh frame. Undistorted images => PINHOLE, no distortion to undo.

Also: ScanNet++ scenes reach ~3.3M points, so the dense forward uses the SAME voxel-dedup +
OOM grid-retry as regionplc_dense_eval_scannetpp.run_scene (score voxel reps, broadcast back).

Requires (Stage 1 done): for each scene under --pp_raw_root/<scene>/dslr/:
  resized_undistorted_images/*.JPG, nerfstudio/transforms_undistorted.json, sam3_labels/<f>.png
and the GFS-VL point cloud at --data_root/<scene>/{coord,color,segment}.npy.

Run (cloudspace):
  python sam3_lift_eval_scannetpp.py --gfsvl_dir .../GFS-VL --data_root .../ScanNetpp/val \
    --vlm_weight .../sparseunet32_636.pth --pp_raw_root .../cgs3d/data/scannetpp_raw/data \
    --scenes 09c1414f1b
"""
import os, sys, glob, json, time, argparse
import numpy as np
import torch
from PIL import Image

# reuse the validated ScanNet++ dense components (build_vlm/construct_input are top100-agnostic;
# IoU/load_segment/grid_dedup are identical to the dense eval)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regionplc_dense_eval_scannetpp import build_vlm, construct_input, IoU, load_segment, grid_dedup


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='ScanNet++ val dir (coord/color/segment .npy per scene)')
    p.add_argument('--vlm_weight', required=True)
    p.add_argument('--pp_raw_root', required=True, help='dir with <scene>/dslr/{resized_undistorted_images,nerfstudio,sam3_labels}')
    p.add_argument('--scenes', default='', help='comma-separated scene ids; empty = all under pp_raw_root')
    p.add_argument('--min_views', type=int, default=1, help='min views a point must be seen to use its sparse vote')
    p.add_argument('--full_val', action='store_true',
                   help='iterate ALL val point clouds in data_root; scenes without DSLR/masks fall back '
                        'to dense-only (guarantees the complete 50/50, matching GFS-VL coverage)')
    p.add_argument('--bootstrap', type=int, default=0,
                   help='if >0, paired-bootstrap CI for the novel-mIoU gain at --tau_report (e.g. 10000)')
    p.add_argument('--tau_report', type=float, default=0.15,
                   help='pre-committed consensus threshold the bootstrap/timing report at (ScanNet++: 0.15)')
    return p.parse_args()


def center_color(coord_np, color_np):
    """GFS-VL val transforms (CenterShift z then no-z; NormalizeColor) -- mirror the dense eval."""
    c = coord_np.copy()
    for apply_z in (True, False):
        mn, mx = c.min(0), c.max(0)
        c = c - np.array([(mn[0]+mx[0])/2, (mn[1]+mx[1])/2, mn[2] if apply_z else 0.0], np.float32)
    return c, (color_np / 127.5 - 1.0)


def dense_predict(vlm, vlm_cfg, coord_c, color_n, voxel_scale):
    """RegionPLC dense per-point preds + softmax confidence, via voxel-dedup + OOM grid-retry
    (mirrors run_scene but also returns confidence for the dense-conf fusion ablation).
    Scores voxel reps, broadcasts preds AND conf back to full resolution via the inverse map."""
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
                    scores = vlm.task_head.forward_ret_dict["seg_scores"].float()  # [Nrep,30]
                    prob = torch.softmax(scores, dim=-1)
                    conf_v, pred_v = prob.max(dim=-1)
                    pred_v = pred_v.cpu().numpy().reshape(-1)
                    conf_v = conf_v.cpu().numpy().reshape(-1)
            finally:
                del coord, color
                torch.cuda.empty_cache()
            if grid != base_grid:
                print(f"  [oom-retry] dense grid {grid:.3f} -> {len(idx_first)} reps")
            return pred_v[inverse], conf_v[inverse]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    raise torch.cuda.OutOfMemoryError("dense forward OOM even at coarsest grid")


def find_transforms(dslr_dir):
    for c in (os.path.join(dslr_dir, 'nerfstudio', 'transforms_undistorted.json'),
              os.path.join(dslr_dir, 'nerfstudio', 'transforms.json')):
        if os.path.isfile(c):
            return c
    return None


def lift_sparse(coord_raw, dslr_dir, novel_eval_ids, min_views, frame_stride=1):
    """Project raw-frame points into each posed DSLR view (nerfstudio OpenGL->OpenCV), read the
    precomputed SAM3 novel-eval-index PNG at that pixel, accumulate per-point per-novel votes.
    Returns (best_score[N], best_eval[N]); best_eval = winning novel eval-index or -1.
    frame_stride>1 uniformly subsamples the posed frames (budget ablation); 1 = all frames
    (default, the validated headline behavior).
    Degrades gracefully (zero votes -> dense-only) if poses or masks are absent."""
    N = coord_raw.shape[0]
    P = len(novel_eval_ids)
    eid_to_col = {e: j for j, e in enumerate(novel_eval_ids)}
    votes = np.zeros((N, P), np.float32)
    seen = np.zeros(N, np.float32)
    # FRAME ALIGNMENT (critical): coord.npy is the raw GFS-VL mesh frame (up=+z), but the
    # ScanNet++ DSLR nerfstudio poses live in a frame rotated by (x,y,z)->(y,x,-z) -- a proper
    # 180-deg rotation about (1,1,0); cameras sit at up=-z. Empirically verified by maximizing
    # GT-novel cross-view hit-rate (overwrite precision 0% -> 45-77% across scenes). Without this
    # the lift projects into a flipped frame and every overwrite is wrong. The dense branch is
    # unaffected (it never projects); only this projection needs the mesh->pose rotation.
    coord_pose = coord_raw[:, [1, 0, 2]] * np.array([1.0, 1.0, -1.0])
    hom = np.concatenate([coord_pose, np.ones((N, 1), np.float64)], 1).T   # 4xN (float64 for inv)

    tf_path = find_transforms(dslr_dir)
    sam_dir = os.path.join(dslr_dir, 'sam3_labels')
    if tf_path is None or not os.path.isdir(sam_dir):
        print(f"  [warn] {dslr_dir}: missing transforms/sam3_labels -> dense-only for this scene")
        return np.zeros(N, np.float32), np.full(N, -1, np.int64)
    T = json.load(open(tf_path))
    g = lambda k: T[k] if k in T else None
    gfx, gfy, gcx, gcy = g('fl_x'), g('fl_y'), g('cx'), g('cy')
    gW, gH = g('w'), g('h')
    frames = list(T.get('frames', [])) + list(T.get('test_frames', []))

    used = 0
    for fr in frames[::frame_stride]:
        name = os.path.splitext(os.path.basename(fr['file_path']))[0]
        png = os.path.join(sam_dir, f'{name}.png')
        if not os.path.isfile(png):
            continue
        # per-frame intrinsic override if present, else global
        fx = fr.get('fl_x', gfx); fy = fr.get('fl_y', gfy)
        cx = fr.get('cx', gcx); cy = fr.get('cy', gcy)
        W = fr.get('w', gW); Hh = fr.get('h', gH)
        if None in (fx, fy, cx, cy):
            continue
        lab = np.array(Image.open(png)).astype(np.int64)                 # HxW eval-index, 0=none
        H, Wl = lab.shape
        # SAM3 masks were made at the label image's size; scale K if json intrinsics differ.
        if W and abs(Wl - W) > 1:
            sx, sy = Wl / float(W), H / float(Hh)
            fx, cx = fx * sx, cx * sx
            fy, cy = fy * sy, cy * sy
        c2w_gl = np.array(fr['transform_matrix'], dtype=np.float64)
        c2w_cv = c2w_gl @ np.diag([1.0, -1.0, -1.0, 1.0])                # OpenGL -> OpenCV cam->world
        cam = (np.linalg.inv(c2w_cv) @ hom).T[:, :3]                     # Nx3
        z = cam[:, 2]
        u = (fx * cam[:, 0] / z + cx).round().astype(np.int64)
        v = (fy * cam[:, 1] / z + cy).round().astype(np.int64)
        valid = (z > 1e-4) & (u >= 0) & (u < Wl) & (v >= 0) & (v < H)
        seen += valid
        idx = np.where(valid)[0]
        e = lab[v[idx], u[idx]]
        for k, ei in enumerate(idx):
            if e[k] > 0 and e[k] in eid_to_col:
                votes[ei, eid_to_col[e[k]]] += 1
        used += 1
    print(f"  [lift] {used} posed frames with masks projected")
    seen = np.maximum(seen, 1.0)
    score = votes / seen[:, None]
    best_col = score.argmax(1)
    best_score = score[np.arange(N), best_col]
    best_eval = np.array(novel_eval_ids)[best_col]
    best_eval[(best_score <= 0) | (seen < min_views)] = -1
    return best_score, best_eval


def main():
    args = parse_args()
    # ---- class setup (mirror regionplc_dense_eval_scannetpp.py) ----
    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark"))
    import top100 as C
    base = list(C.CLASS_LABELS_BASE)
    novel = [c for c in C.CLASS_LABELS_BASE_NOVEL if c not in set(base)]
    eval_names = base + novel                                          # 30 classes
    name_to_eval = {n: i for i, n in enumerate(eval_names)}
    BASE_IDX = list(range(len(base)))
    NOVEL_IDX = list(range(len(base), len(eval_names)))
    novel_eval_ids = list(NOVEL_IDX)
    names100 = list(C.CLASS_LABELS_100)
    raw_to_eval = np.full(len(names100), -1, np.int64)
    for rid, nm in enumerate(names100):
        if nm in name_to_eval:
            raw_to_eval[rid] = name_to_eval[nm]

    vlm, vlm_cfg = build_vlm(args.gfsvl_dir, eval_names, args.vlm_weight)
    voxel_scale = vlm_cfg.DATA_CONFIG.DATA_PROCESSOR.voxel_scale

    if args.full_val:
        scenes = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.data_root, '*')))
                  if os.path.isdir(p)]
    else:
        scenes = [s for s in args.scenes.split(',') if s] or \
                 [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.pp_raw_root, '*')))]
    print(f"[run] {len(scenes)} scenes (full_val={args.full_val})")

    cache = []
    dense_t = lift_t = 0.0                                       # for the runtime table
    for si, scene in enumerate(scenes):
        sc = os.path.join(args.data_root, scene)
        dslr = os.path.join(args.pp_raw_root, scene, 'dslr')
        has_masks = os.path.isdir(os.path.join(dslr, 'sam3_labels'))
        if not os.path.isdir(sc):
            print(f"  [skip {scene}] missing pointcloud"); continue
        if not has_masks and not args.full_val:
            print(f"  [skip {scene}] missing sam3_labels"); continue
        coord_raw = np.load(os.path.join(sc, 'coord.npy')).astype(np.float32)
        color_np = np.load(os.path.join(sc, 'color.npy')).astype(np.float32)
        seg = load_segment(os.path.join(sc, 'segment.npy'))

        coord_c, color_n = center_color(coord_raw, color_np)
        t0 = time.time(); dense, conf = dense_predict(vlm, vlm_cfg, coord_c, color_n, voxel_scale); dense_t += time.time() - t0
        if has_masks:
            t0 = time.time()
            best_score, best_eval = lift_sparse(coord_raw.astype(np.float64), dslr, novel_eval_ids, args.min_views)
            lift_t += time.time() - t0
        else:
            # dense-only fallback: no posed DSLR for this scene -> zero votes, fused == dense.
            best_score = np.zeros(len(dense), np.float32)
            best_eval = np.full(len(dense), -1, np.int64)
            print(f"  [dense-only {scene}] no DSLR/masks")
        gt = np.where((seg >= 0) & (seg < len(names100)),
                      raw_to_eval[np.clip(seg, 0, len(names100)-1)], -1)
        cache.append(dict(dense=dense, conf=conf, best_score=best_score,
                          best_eval=best_eval, gt=gt, valid=gt >= 0))
        print(f"  [{si+1}/{len(scenes)}] {scene}: {len(dense)} pts, dense_conf med {np.median(conf):.2f}, "
              f"sparse-voted pts {(best_eval >= 0).sum()}")

    if not cache:
        print("no scenes evaluated"); return

    def hm(b, n): return 2*b*n/(b+n) if (b+n) > 0 else 0.0

    accd = IoU(len(eval_names))
    for s in cache: accd.add(s['dense'], s['gt'], s['valid'])
    bd, nd = accd.miou(BASE_IDX), accd.miou(NOVEL_IDX)
    print(f"\n=== ScanNet++ STEP 2: SAM3 sparse + naive fusion (training-free) ===")
    print(f"  D) dense (RegionPLC)          base {bd:.2f} | novel {nd:.2f} | HM {hm(bd,nd):.2f}")

    # override dense with SAM3 novel iff sparse agreement >= vt AND dense unconfident (<= dc).
    # dc=1.01 reproduces NAIVE fusion (no dense gate).
    # NOTE: ScanNet++ vote ratios are ~10x lower than ScanNet200's: high-overlap wide-FOV DSLR
    # photography inflates the per-point view count (denominator), and the pinhole lift has no
    # depth/occlusion test, so in-frustum-but-occluded points are counted as "seen". Observed
    # best_score maxes ~0.19, so the ScanNet200 vt=0.5 selects nothing. Sweep at ScanNet++ scale.
    VT = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    DC = [0.50, 0.90, 1.01]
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
    print(f"  projection + consensus    {lift_t/ns:6.2f} s/scene   (SAM3 inference timed in gen_sam3_pp_masks)")

    if args.bootstrap:
        from boot_ci import paired_bootstrap_novel
        dlt, lo, hi = paired_bootstrap_novel(cache, NOVEL_IDX, args.tau_report, args.bootstrap)
        print(f"\n=== PAIRED BOOTSTRAP novel mIoU (tau={args.tau_report}, {ns} scenes, {args.bootstrap} resamples) ===")
        print(f"  delta novel mIoU = {dlt:+.2f}   95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == '__main__':
    main()
