"""
Stage 2 / TASK 1 (OPTION A, per-concept) for the label-free-reward paper.

Precompute the FROZEN pipeline outputs for every ScanNet scene in SQA3D / ScanQA / ScanRefer,
so GRPO reward computation is a pure lookup at train time (never re-runs RegionPLC or SAM3).

OPTION A (no shortcuts): the concept id space is the FULL ScanNet200 (200 classes), and we cache
the PER-CONCEPT cross-view agreement s_i(n) -- not a single global-argmax winner. This makes the
reward's pseudo-mask per-concept, omega_n = {i : s_i(n) >= tau}, so it is independent of which
other concepts were prompted (vocabulary-invariant) and correct for an arbitrary query concept.

Paper notation:
  s_i(n)   = votes_i(n) / seen_i        cross-view agreement of concept n at point i
  seen_i   = # posed views point i is in-frustum
  d_i      = argmax_c f_d(P)_{i,c}      dense RegionPLC label   (over the 200 space)
  kappa_i  = max_c softmax(f_d(P)_i)_c  dense confidence
  omega_n  = {i : s_i(n) >= tau}        derived at reward time (build_omega_n below)
  z_n      = 1[ max_i s_i(n) >= tau ]   presence

We store s_i(n) SPARSELY (COO: point, concept, value) because per point only a few concepts vote.

Per scene <out_dir>/<scene>.npz:
  # sparse per-(point,concept) agreement
  s_pt        int32   (M,)   point index
  s_concept   int16   (M,)   concept id (index into concept_names)
  s_val       float32 (M,)   s_i(concept)
  seen        float32 (N,)   views each point was in-frustum
  # per point
  d_i         int32   (N,)
  kappa_i     float32 (N,)
  coord       float32 (N,3)  point_cloud for lift_box_to_points()
  # per concept
  concept_names  (200,)      canonical id space (ScanNet200)
  z_n            bool (200,)
  # per posed frame (for reward-time box->points)
  frame_names    (F,)
  T_world_to_cam float32 (F,4,4) = inv(cam->world pose)
  K              float32 (3,3)   shared color intrinsics
  H, W           int
  tau            float

REUSES the validated pipeline: regionplc_dense_eval.build_vlm and
sam3_lift_eval.{dense_predict, center_color, load_K} (identical coordinate conventions / OpenCV
pinhole). The per-concept lift below mirrors sam3_lift_eval.lift_sparse's projection math exactly,
but accumulates PER CONCEPT instead of argmax-reducing.

PREREQUISITE (GPU): per-concept SAM3 masks from gen_sam3_pc_masks.py (option A) at
  <masks_root>/<scene>/<frame>.npz   (concept_ids, packed masks, scores, H, W)

Run (GPU box):
  python cache_pipeline_outputs.py --gfsvl_dir $G/GFS-VL \
    --data_root $G/GFS-VL/data/ScanNet/val --frames_root $D/frames2d --masks_root ./masks \
    --vlm_weight $G/GFS-VL/pretrain_weights/3d_vlm_weight/sparseunet32_636.pth \
    --scene_ids splits/scanqa_sqa3d_scenes.txt --out_dir outputs/pipeline_cache --tau 0.5
"""
import os
import sys
import glob
import json
import time
import argparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regionplc_dense_eval import build_vlm, construct_input             # noqa: E402
from sam3_lift_eval import center_color, load_K                         # noqa: E402


def dense_predict_with_prob(vlm, vlm_cfg, coord_centered, color_norm):
    """RegionPLC prediction while retaining the complete class distribution.

    Returns
    -------
    d_i : int64 (N,)
        Dense top-1 concept id.
    kappa_i : float32 (N,)
        Maximum dense softmax probability.
    d_prob : float32 (N,C)
        Complete dense semantic distribution before argmax collapse.
    """
    with torch.no_grad():
        d = construct_input(
            torch.from_numpy(coord_centered).cuda(),
            torch.from_numpy(color_norm).cuda(),
            vlm_cfg,
        )
        vlm(d)

        scores = vlm.task_head.forward_ret_dict["seg_scores"].float()
        d_prob = torch.softmax(scores, dim=-1)
        kappa_i, d_i = d_prob.max(dim=-1)

        return (
            d_i.cpu().numpy().reshape(-1),
            kappa_i.cpu().numpy().reshape(-1),
            d_prob.cpu().numpy(),
        )


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='<scene>/{coord.npy,color.npy} point clouds.')
    p.add_argument('--frames_root', required=True, help='<scene>/{pose,intrinsic/intrinsic_color.txt}.')
    p.add_argument('--masks_root', default='masks', help='per-concept SAM3 masks (gen_sam3_pc_masks.py).')
    p.add_argument('--vlm_weight', required=True, help='ABSOLUTE path to sparseunet32_636.pth.')
    p.add_argument('--out_dir', default='outputs/pipeline_cache')
    p.add_argument('--tau', type=float, default=0.5, help='consensus threshold for z_n (0.5 SN / 0.15 pp).')
    p.add_argument('--min_views', type=int, default=1)
    p.add_argument('--scene_ids', default='', help='txt, one scene_id per line.')
    p.add_argument('--scanqa_json', default='')
    p.add_argument('--sqa3d_json', default='')
    p.add_argument('--scenes', default='', help='comma-separated override.')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--limit', type=int, default=0)
    return p.parse_args()


def concept_vocab(gfsvl_dir):
    sys.path.insert(0, os.path.join(
        gfsvl_dir, "pointcept/datasets/preprocessing/scannet/meta_data"))
    import scannet200_constants as C
    return list(C.CLASS_LABELS_200)                    # index = canonical concept id


# --------------------------------------------------------------------------- #
def _scene_ids_from_json(path):
    """ASSUMPTION: records carry the scene id under one of these keys; ids match scene\\d{4}_\\d{2}."""
    with open(path) as f:
        data = json.load(f)
    records = data if isinstance(data, list) else data.get('data', data.get('questions', []))
    keys = ('scene_id', 'scene', 'scan_id', 'scannet_scene_id')
    out = set()
    for r in records:
        if isinstance(r, dict):
            for k in keys:
                if isinstance(r.get(k), str):
                    out.add(r[k]); break
    return out


def collect_scene_ids(args):
    ids = set()
    if args.scenes:
        ids |= {s for s in args.scenes.split(',') if s}
    if args.scene_ids:
        with open(args.scene_ids) as f:
            ids |= {ln.strip() for ln in f if ln.strip() and not ln.startswith('#')}
    if args.scanqa_json:
        ids |= _scene_ids_from_json(args.scanqa_json)
    if args.sqa3d_json:
        ids |= _scene_ids_from_json(args.sqa3d_json)
    return sorted(ids)


# --------------------------------------------------------------------------- #
def _load_pose(frames_scene, name):
    f = os.path.join(frames_scene, 'pose', f'{name}.txt')
    if not os.path.isfile(f):
        return None
    pose = np.loadtxt(f).astype(np.float64)
    return pose if (pose.shape == (4, 4) and np.isfinite(pose).all()) else None


def lift_perconcept(coord_raw, masks_scene, frames_scene, min_views):
    """Per-concept cross-view agreement. Mirrors sam3_lift_eval.lift_sparse's projection
    (cam = inv(pose) @ [X;1]; pinhole with intrinsic_color) but accumulates votes PER CONCEPT
    from the per-concept packed masks, instead of argmax-reducing per pixel.

    Returns (s_pt, s_concept, s_val, seen, n_frames):
      s_pt/s_concept/s_val = sparse COO of s_i(n) for all nonzero entries.
      seen[N] = # views each point was in-frustum.  n_frames = frames actually used."""
    N = coord_raw.shape[0]
    intr = os.path.join(frames_scene, 'intrinsic', 'intrinsic_color.txt')
    if not (os.path.isfile(intr) and os.path.isdir(masks_scene)):
        return (np.empty(0, np.int32), np.empty(0, np.int16),
                np.empty(0, np.float32), np.zeros(N, np.float32), 0)
    K = load_K(intr)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hom = np.concatenate([coord_raw, np.ones((N, 1), np.float32)], 1).T   # 4xN

    seen = np.zeros(N, np.float32)
    votes = {}                                          # concept_id -> np.float32[N]
    n_frames = 0
    for mpath in sorted(glob.glob(os.path.join(masks_scene, '*.npz'))):
        name = os.path.splitext(os.path.basename(mpath))[0]
        pose = _load_pose(frames_scene, name)
        if pose is None:
            continue
        d = np.load(mpath)
        H, W = int(d['H']), int(d['W'])
        cam = (np.linalg.inv(pose) @ hom).T[:, :3]
        z = cam[:, 2]
        u = (fx * cam[:, 0] / z + cx).round().astype(np.int64)
        v = (fy * cam[:, 1] / z + cy).round().astype(np.int64)
        valid = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        seen += valid
        n_frames += 1
        idx = np.where(valid)[0]
        if idx.size == 0 or d['concept_ids'].size == 0:
            continue
        vv, uu = v[idx], u[idx]
        flat = vv * W + uu
        for cid, packed in zip(d['concept_ids'], d['masks']):
            mask_flat = np.unpackbits(packed, count=H * W).astype(bool)
            hit = mask_flat[flat]                       # bool over idx
            if not hit.any():
                continue
            arr = votes.get(int(cid))
            if arr is None:
                arr = np.zeros(N, np.float32); votes[int(cid)] = arr
            arr[idx[hit]] += 1.0

    seen_safe = np.maximum(seen, 1.0)
    s_pt, s_concept, s_val = [], [], []
    for cid, arr in votes.items():
        s = arr / seen_safe
        s[seen < min_views] = 0.0
        nz = np.where(s > 0)[0]
        if nz.size == 0:
            continue
        s_pt.append(nz.astype(np.int32))
        s_concept.append(np.full(nz.size, cid, np.int16))
        s_val.append(s[nz].astype(np.float32))
    if s_pt:
        return (np.concatenate(s_pt), np.concatenate(s_concept),
                np.concatenate(s_val), seen, n_frames)
    return (np.empty(0, np.int32), np.empty(0, np.int16),
            np.empty(0, np.float32), seen, n_frames)


def load_posed_frames(masks_scene, frames_scene):
    """Posed frames used for lifting (those with a mask npz AND a finite pose). Returns
    (frame_names, T_world_to_cam[F,4,4], K[3,3], H, W) or None. T_world_to_cam = inv(pose),
    plugging straight into lift_box_to_points()."""
    intr = os.path.join(frames_scene, 'intrinsic', 'intrinsic_color.txt')
    if not (os.path.isfile(intr) and os.path.isdir(masks_scene)):
        return None
    K = load_K(intr)
    names, mats = [], []
    H = W = 0
    for mpath in sorted(glob.glob(os.path.join(masks_scene, '*.npz'))):
        name = os.path.splitext(os.path.basename(mpath))[0]
        pose = _load_pose(frames_scene, name)
        if pose is None:
            continue
        if H == 0:
            d = np.load(mpath); H, W = int(d['H']), int(d['W'])
        names.append(name)
        mats.append(np.linalg.inv(pose))
    if not names:
        return None
    return names, np.stack(mats).astype(np.float32), K.astype(np.float32), int(H), int(W)


# --------------------------------------------------------------------------- #
def build_omega_n(cache_npz, concept_name, tau):
    """Reward-time pseudo-mask omega_n = {i : s_i(n) >= tau} from a loaded per-concept cache."""
    names = list(cache_npz['concept_names'])
    if concept_name not in names:
        return np.empty(0, np.int64)
    cid = names.index(concept_name)
    sel = (cache_npz['s_concept'] == cid) & (cache_npz['s_val'] >= tau)
    return cache_npz['s_pt'][sel].astype(np.int64)


def concept_agreement_vector(cache_npz, concept_name, n_points):
    """Dense s_i(n) over all points for one concept (0 where no vote). Use for the process
    potential Phi_k = mean_{i in R_k} s_i(n) and the agreement-weighted grounding reward."""
    s = np.zeros(n_points, np.float32)
    names = list(cache_npz['concept_names'])
    if concept_name in names:
        cid = names.index(concept_name)
        sel = cache_npz['s_concept'] == cid
        s[cache_npz['s_pt'][sel]] = cache_npz['s_val'][sel]
    return s


# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    # build_vlm() chdirs into the GFS-VL config dir, so any RELATIVE path arg would be
    # resolved against that dir afterwards (the loop's coord.npy check, mask glob, and
    # out_path all run post-chdir). Resolve every path to absolute up front so the script
    # is cwd-independent regardless of where it's launched from.
    for k in ('gfsvl_dir', 'data_root', 'frames_root', 'masks_root', 'out_dir',
              'vlm_weight', 'scene_ids', 'scanqa_json', 'sqa3d_json'):
        v = getattr(args, k)
        if v:
            setattr(args, k, os.path.abspath(v))
    os.makedirs(args.out_dir, exist_ok=True)
    names = concept_vocab(args.gfsvl_dir)                 # 200 ScanNet200 names
    concept_names = np.array(names)

    scenes = collect_scene_ids(args)
    if args.limit:
        scenes = scenes[:args.limit]
    if not scenes:
        sys.exit("No scene ids. Provide --scene_ids / --scanqa_json / --sqa3d_json / --scenes.")
    print(f"[run] {len(scenes)} scenes, {len(names)}-concept space -> {args.out_dir} (tau={args.tau})")

    # RegionPLC dense head over the SAME 200-concept space (open-vocab), so d_i shares the space.
    vlm, vlm_cfg = build_vlm(args.gfsvl_dir, names, args.vlm_weight)

    done = skipped = missing = 0
    t0_all = time.time()
    for si, scene in enumerate(scenes):
        out_path = os.path.join(args.out_dir, f"{scene}.npz")
        if os.path.isfile(out_path) and not args.overwrite:
            skipped += 1
            print(f"  [{si+1}/{len(scenes)}] {scene}: cached, skip")
            continue

        # preprocess_scannet routes a scene into train/ | val/ | test/ by ScanNet's split files,
        # so --data_root may be the parent (data/scannet_pc) rather than a specific split. Resolve
        # <data_root>/<scene> first, then <data_root>/{train,val,test}/<scene>.
        sc = os.path.join(args.data_root, scene)
        if not os.path.isfile(os.path.join(sc, 'coord.npy')):
            for split in ('train', 'val', 'test'):
                cand = os.path.join(args.data_root, split, scene)
                if os.path.isfile(os.path.join(cand, 'coord.npy')):
                    sc = cand
                    break
        fs = os.path.join(args.frames_root, scene)
        ms = os.path.join(args.masks_root, scene)
        if not os.path.isfile(os.path.join(sc, 'coord.npy')):
            missing += 1
            print(f"  [{si+1}/{len(scenes)}] {scene}: no coord.npy under {args.data_root}[/train|val|test] -> preprocess PC first")
            continue
        if not os.path.isdir(ms):
            missing += 1
            print(f"  [{si+1}/{len(scenes)}] {scene}: no per-concept masks at {ms} -> run gen_sam3_pc_masks.py")
            continue

        coord_raw = np.load(os.path.join(sc, 'coord.npy')).astype(np.float32)
        color_np = np.load(os.path.join(sc, 'color.npy')).astype(np.float32)

        coord_c, color_n = center_color(coord_raw, color_np)
        td = time.time(); d_i, kappa_i, d_prob = dense_predict_with_prob(vlm, vlm_cfg, coord_c, color_n); td = time.time() - td
        tl = time.time()
        s_pt, s_concept, s_val, seen, nfr = lift_perconcept(coord_raw, ms, fs, args.min_views)
        tl = time.time() - tl

        # presence z_n = 1[ max_i s_i(n) >= tau ]
        z_n = np.zeros(len(names), bool)
        clears = s_val >= args.tau
        z_n[np.unique(s_concept[clears]).astype(np.int64)] = True

        fr = load_posed_frames(ms, fs)
        if fr is None:
            fnames = np.array([], dtype='U'); T_wc = np.empty((0, 4, 4), np.float32)
            Kc = np.zeros((3, 3), np.float32); H = W = 0
            print(f"      [warn] {scene}: no usable posed frames; grounding reward will be empty.")
        else:
            fn, T_wc, Kc, H, W = fr
            fnames = np.array(fn, dtype='U')

        np.savez_compressed(
            out_path,
            scene_id=scene,
            s_pt=s_pt, s_concept=s_concept, s_val=s_val, seen=seen.astype(np.float32),
            d_i=d_i.astype(np.int32), kappa_i=kappa_i.astype(np.float32),
            d_prob=d_prob.astype(np.float16), coord=coord_raw,
            concept_names=concept_names, z_n=z_n,
            frame_names=fnames, T_world_to_cam=T_wc, K=Kc,
            H=np.int64(H), W=np.int64(W), tau=np.float32(args.tau),
        )
        done += 1
        print(f"  [{si+1}/{len(scenes)}] {scene}: {len(d_i)} pts, {nfr} frames, "
              f"{len(np.unique(s_concept))} concepts voted, {int(z_n.sum())} present@tau, "
              f"{s_pt.size} sparse entries (dense {td:.1f}s + lift {tl:.1f}s)")

    print(f"\n[done] cached {done}, skipped {skipped}, missing {missing} of {len(scenes)} "
          f"in {(time.time()-t0_all)/60:.1f} min -> {args.out_dir}")


if __name__ == '__main__':
    main()
