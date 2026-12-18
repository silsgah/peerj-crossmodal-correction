"""
Few-shot variant of the sparse branch: validate SAM3 novel votes against RegionPLC feature
prototypes built from GFS-VL's K-shot SUPPORT scenes. This makes the method genuinely few-shot
(uses the support, not just class names) and is training-free + needs NO downloads (the support
train point clouds ship in ScanNet200.tar.gz).

Mechanism: for novel class c, prototype = L2-normalized mean RegionPLC per-point feature over the
class-c points of its K support scenes (regis_5 set). A query point p is relabeled to SAM3's
novel class c iff (cross-view agreement s_p >= vt) AND (cos(feat_p, proto_c) >= sim). sim=-1
disables the prototype gate = the open-vocab (text-only) baseline, so the sweep shows directly
whether the few-shot support adds value over open-vocab.

ID mapping (verified): regis class id == contiguous train id == index into CLASS_LABELS_200 ==
the value stored in segment200.npy. trainid -> name -> eval index (base+novel).

Run (cloudspace):
  python fewshot_proto_eval.py --gfsvl_dir .../GFS-VL --data_root .../ScanNet200/val \
    --vlm_weight .../sparseunet32_636.pth --frames_root .../frames2d \
    --regis .../ScanNet200/sc200_regis_5_10.txt --scenes <csv>
"""
import os, sys, glob, argparse
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regionplc_dense_eval import build_vlm, construct_input, IoU
from sam3_lift_eval import center_color, lift_sparse


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='ScanNet200 val dir')
    p.add_argument('--train_root', default='', help='ScanNet200 train dir (default: sibling of data_root)')
    p.add_argument('--vlm_weight', required=True)
    p.add_argument('--frames_root', required=True)
    p.add_argument('--regis', required=True, help='sc200_regis_5_XX.txt (K-shot support set)')
    p.add_argument('--scenes', default='')
    return p.parse_args()


def feats_predict(vlm, vlm_cfg, coord_centered, color_norm):
    """RegionPLC per-point (pred, conf, L2-normalized feature)."""
    with torch.no_grad():
        d = construct_input(torch.from_numpy(coord_centered).cuda(),
                            torch.from_numpy(color_norm).cuda(), vlm_cfg)
        vlm(d)
        rd = vlm.task_head.forward_ret_dict
        scores = rd["seg_scores"].float()
        prob = torch.softmax(scores, dim=-1)
        conf, preds = prob.max(dim=-1)
        feat = torch.nn.functional.normalize(rd["all_feats"].float(), dim=-1)
        return preds.cpu().numpy().reshape(-1), conf.cpu().numpy().reshape(-1), feat.cpu().numpy()


def main():
    args = parse_args()
    train_root = args.train_root or os.path.join(os.path.dirname(args.data_root.rstrip('/')), 'train')

    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannet/meta_data"))
    import scannet200_constants as C
    base = list(C.CLASS_LABELS_BASE)
    novel = [c for c in C.CLASS_LABELS_BASE_NOVEL if c not in set(base)]
    eval_names = base + novel
    name_to_eval = {n: i for i, n in enumerate(eval_names)}
    BASE_IDX = list(range(len(base))); NOVEL_IDX = list(range(len(base), len(eval_names)))
    novel_eval_ids = list(NOVEL_IDX)
    names200 = list(C.CLASS_LABELS_200)
    raw_to_eval = np.full(len(names200), -1, np.int64)          # trainid -> eval index
    for tid, nm in enumerate(names200):
        if nm in name_to_eval:
            raw_to_eval[tid] = name_to_eval[nm]

    # regis: trainid -> [support scenes]; remap to eval index
    sup_by_eval = defaultdict(list)
    for ln in open(args.regis):
        tid, sc = ln.split('\t'); tid = int(tid)
        ev = raw_to_eval[tid]
        if ev >= 0:
            sup_by_eval[ev].append(sc.strip().split('/')[-1])
    P = len(novel_eval_ids)
    eid_to_col = {e: j for j, e in enumerate(novel_eval_ids)}

    vlm, vlm_cfg = build_vlm(args.gfsvl_dir, eval_names, args.vlm_weight)

    # ---- build support prototypes (dedupe scenes; run RegionPLC once each) ----
    need_scenes = sorted({s for v in sup_by_eval.values() for s in v})
    print(f"[proto] {len(need_scenes)} unique support scenes for {len(sup_by_eval)} novel classes")
    proto_sum = np.zeros((P, 512), np.float64); proto_cnt = np.zeros(P, np.float64)
    # which eval classes does each scene supply?
    scene_classes = defaultdict(list)
    for ev, scs in sup_by_eval.items():
        for s in scs: scene_classes[s].append(ev)
    for i, s in enumerate(need_scenes):
        sc = os.path.join(train_root, s)
        if not os.path.isdir(sc):
            print(f"  [miss] {s}"); continue
        coord = np.load(os.path.join(sc, 'coord.npy')).astype(np.float32)
        color = np.load(os.path.join(sc, 'color.npy')).astype(np.float32)
        seg = np.load(os.path.join(sc, 'segment200.npy')).reshape(-1).astype(np.int64)
        cc, cn = center_color(coord, color)
        _, _, feat = feats_predict(vlm, vlm_cfg, cc, cn)
        for ev in scene_classes[s]:
            tid = names200.index(eval_names[ev])           # eval -> name -> trainid
            m = seg == tid
            if m.any():
                proto_sum[eid_to_col[ev]] += feat[m].sum(0); proto_cnt[eid_to_col[ev]] += m.sum()
        if (i+1) % 25 == 0: print(f"  proto {i+1}/{len(need_scenes)}")
    proto = proto_sum / np.maximum(proto_cnt[:, None], 1)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-6)
    print(f"[proto] built {(proto_cnt>0).sum()}/{P} novel prototypes (rest have no support points)")

    # ---- query scenes: cache dense + feats + sparse ----
    scenes = [s for s in args.scenes.split(',') if s] or \
             [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.frames_root, '*')))]
    cache = []
    for si, scene in enumerate(scenes):
        scd = os.path.join(args.data_root, scene); sf = os.path.join(args.frames_root, scene)
        if not (os.path.isdir(scd) and os.path.isdir(os.path.join(sf, 'sam3_labels'))):
            print(f"  [skip {scene}]"); continue
        coord = np.load(os.path.join(scd, 'coord.npy')).astype(np.float32)
        color = np.load(os.path.join(scd, 'color.npy')).astype(np.float32)
        seg = np.load(os.path.join(scd, 'segment200.npy')).reshape(-1).astype(np.int64)
        cc, cn = center_color(coord, color)
        dense, conf, feat = feats_predict(vlm, vlm_cfg, cc, cn)
        bs, be = lift_sparse(coord, sf, novel_eval_ids, 1)
        # prototype similarity of each point to its predicted novel class
        sim = np.full(len(dense), -1.0, np.float32)
        for j, e in enumerate(novel_eval_ids):
            if proto_cnt[j] == 0: continue
            mask = be == e
            if mask.any():
                sim[mask] = feat[mask] @ proto[j]
        gt = np.where((seg >= 0) & (seg < len(names200)), raw_to_eval[np.clip(seg, 0, len(names200)-1)], -1)
        cache.append(dict(dense=dense, bs=bs, be=be, sim=sim, gt=gt, valid=gt >= 0))
        print(f"  [{si+1}/{len(scenes)}] {scene}")

    def hm(b, n): return 2*b*n/(b+n) if (b+n) > 0 else 0.0
    accd = IoU(len(eval_names))
    for s in cache: accd.add(s['dense'], s['gt'], s['valid'])
    bd, nd = accd.miou(BASE_IDX), accd.miou(NOVEL_IDX)
    print(f"\n=== FEW-SHOT PROTOTYPE-GATED FUSION ===")
    print(f"  D) dense                  base {bd:.2f} | novel {nd:.2f} | HM {hm(bd,nd):.2f}")
    for vt in [0.4, 0.5]:
        for smin in [-1.0, 0.0, 0.1, 0.2, 0.3]:
            acc = IoU(len(eval_names))
            for s in cache:
                fused = s['dense'].copy()
                take = (s['bs'] >= vt) & (s['sim'] >= smin)
                fused[take] = s['be'][take]
                acc.add(fused, s['gt'], s['valid'])
            b, n = acc.miou(BASE_IDX), acc.miou(NOVEL_IDX)
            tag = "openvocab" if smin < 0 else "few-shot "
            print(f"  {tag} vt={vt} sim>= {smin:<5} base {b:.2f} | novel {n:.2f} | HM {hm(b,n):.2f}"
                  f"  (base {b-bd:+.2f}, novel {n-nd:+.2f})")
    print("  >>> few-shot (sim gate) WINS iff some sim>=t beats the openvocab (sim=-1) row at vt.")


if __name__ == '__main__':
    main()
