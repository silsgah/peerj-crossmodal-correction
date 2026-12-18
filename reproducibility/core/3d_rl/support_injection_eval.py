"""
Support-injection ablation: is the K-shot support necessary once cross-view consistency is
applied? We inject GFS-VL's support at the TWO loci that reuse cached sam3_labels + frozen
RegionPLC features (no GPU re-inference), and measure the change in NOVEL mIoU against the
identical support-free run, with a PRE-COMMITTED paired-bootstrap 95% CI. A locus is declared
NULL iff its CI contains zero. (L3, exemplar prompting, lives in gen_sam3_pc_masks.py, not here.)

This is a MEASUREMENT / falsification tool, not a method improvement: a non-null result would
break the open-vocab framing, and the script is built to surface that honestly.

  L1  fusion arbitration (metric gate):   admit a lifted vote for n at point i only if
      cos(phi_i, q_n) >= sim. q_n = L2-normalized mean RegionPLC feature over class-n support
      points. sim=-1 disables the gate = support-free baseline. (Reproduces fewshot_proto_eval.)
  L2  dense classification (prototypical logit fusion): blend the support prototype into the
      dense novel SCORE before reconciliation, in the model's own score space so alpha=0 is
      exactly the open-vocab dense branch and alpha=1 is a prototypical few-shot classifier:
          tilde_s[i,n] = (1-a) * seg_scores[i,n] + a * logit_scale * cos(phi_i, q_n)
      base columns unchanged; re-argmax over all 57; THEN apply the same vt consistency fusion.

Everything is training-free and needs NO downloads (support train clouds ship in ScanNet200.tar.gz).
Intended for the 25-scene dev set (caches per-point scores in RAM); not for full 312-scene val.

Run (cloudspace):
  python support_injection_eval.py --gfsvl_dir .../GFS-VL --data_root .../ScanNet200/val \
    --vlm_weight .../sparseunet32_636.pth --frames_root .../frames2d \
    --regis .../ScanNet200/sc200_regis_5_10.txt --scenes <csv> --mode both --vt 0.5
"""
import os, sys, glob, argparse
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regionplc_dense_eval import build_vlm, construct_input          # validated M1 plumbing
from sam3_lift_eval import center_color, lift_sparse                 # validated M2 plumbing


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--data_root', required=True, help='ScanNet200 val dir')
    p.add_argument('--train_root', default='', help='ScanNet200 train dir (default: sibling of data_root)')
    p.add_argument('--vlm_weight', required=True)
    p.add_argument('--frames_root', required=True)
    p.add_argument('--regis', required=True, help='sc200_regis_5_XX.txt (K-shot support set)')
    p.add_argument('--scenes', default='', help='comma-separated; empty = all under frames_root')
    p.add_argument('--mode', default='both', choices=['gate', 'logit_fusion', 'both'])
    p.add_argument('--vt', type=float, default=0.5, help='pre-committed cross-view consistency threshold')
    p.add_argument('--alpha_sweep', default='0,0.25,0.5,0.75,1.0', help='L2 prototype-vs-text blend')
    p.add_argument('--sim_sweep', default='-1,0.0,0.1,0.2,0.3', help='L1 prototype-gate thresholds (-1 = off)')
    p.add_argument('--bootstrap', type=int, default=10000, help='paired-bootstrap resamples for the CI')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def scores_feats_predict(vlm, vlm_cfg, coord_centered, color_norm):
    """One frozen RegionPLC forward -> (seg_scores[N,57], conf[N], L2-normalized feat[N,512]).
    seg_scores = logit_scale * cos(phi, text_embed) (see PLA text_seg_head.forward)."""
    with torch.no_grad():
        d = construct_input(torch.from_numpy(coord_centered).cuda(),
                            torch.from_numpy(color_norm).cuda(), vlm_cfg)
        vlm(d)
        rd = vlm.task_head.forward_ret_dict
        scores = rd["seg_scores"].float()                            # [N,57], -1e6 on invalid cols
        conf = torch.softmax(scores, dim=-1).max(dim=-1).values
        feat = torch.nn.functional.normalize(rd["all_feats"].float(), dim=-1)
        return scores.cpu().numpy(), conf.cpu().numpy().reshape(-1), feat.cpu().numpy()


def per_class_iu(pred, gt, valid, ncls):
    """Per-class intersection/union vectors for one scene (so we can bootstrap over scenes)."""
    inter = np.zeros(ncls); union = np.zeros(ncls)
    pv, gv = pred[valid], gt[valid]
    for c in np.unique(np.concatenate([pv, gv])):
        if c < 0:
            continue
        c = int(c)
        p = pv == c; g = gv == c
        inter[c] += np.logical_and(p, g).sum()
        union[c] += np.logical_or(p, g).sum()
    return inter, union


def miou(inter, union, idxs):
    v = [inter[i] / union[i] for i in idxs if union[i] > 0]
    return float(np.mean(v)) * 100 if v else 0.0


def hm(b, n):
    return 2 * b * n / (b + n) if (b + n) > 0 else 0.0


def bootstrap_delta(per_scene_var, per_scene_base, novel_idx, n_boot, rng):
    """Paired bootstrap over scenes of [novel mIoU(variant) - novel mIoU(baseline)].
    per_scene_* are lists of (inter[57], union[57]). Returns (mean_delta, lo95, hi95)."""
    S = len(per_scene_base)
    iv = np.stack([x[0] for x in per_scene_var]);  uv = np.stack([x[1] for x in per_scene_var])
    ib = np.stack([x[0] for x in per_scene_base]);  ub = np.stack([x[1] for x in per_scene_base])
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, S, S)
        dv = miou(iv[s].sum(0), uv[s].sum(0), novel_idx)
        db = miou(ib[s].sum(0), ub[s].sum(0), novel_idx)
        deltas[b] = dv - db
    return float(deltas.mean()), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main():
    args = parse_args()
    train_root = args.train_root or os.path.join(os.path.dirname(args.data_root.rstrip('/')), 'train')
    rng = np.random.default_rng(args.seed)

    # ---- class setup (mirror M1/M2) ----
    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannet/meta_data"))
    import scannet200_constants as C
    base = list(C.CLASS_LABELS_BASE)
    novel = [c for c in C.CLASS_LABELS_BASE_NOVEL if c not in set(base)]
    eval_names = base + novel
    name_to_eval = {n: i for i, n in enumerate(eval_names)}
    NC = len(eval_names)
    BASE_IDX = list(range(len(base))); NOVEL_IDX = list(range(len(base), NC))
    novel_eval_ids = list(NOVEL_IDX)                                 # eval indices 12..56
    eid_to_col = {e: j for j, e in enumerate(novel_eval_ids)}        # eval idx -> 0..44
    P = len(novel_eval_ids)
    names200 = list(C.CLASS_LABELS_200)
    raw_to_eval = np.full(len(names200), -1, np.int64)
    for tid, nm in enumerate(names200):
        if nm in name_to_eval:
            raw_to_eval[tid] = name_to_eval[nm]

    vlm, vlm_cfg = build_vlm(args.gfsvl_dir, eval_names, args.vlm_weight)
    ls = vlm.task_head.logit_scale                                  # match head: exp() iff Parameter
    logit_scale = float(ls.exp().item()) if isinstance(ls, torch.nn.Parameter) else float(ls)
    print(f"[setup] {len(base)} base + {P} novel; logit_scale = {logit_scale:.3f}")

    # ---- build K-shot support prototypes (dedupe support scenes, RegionPLC once each) ----
    sup_by_eval = defaultdict(list)
    for ln in open(args.regis):
        tid, sc = ln.split('\t'); ev = raw_to_eval[int(tid)]
        if ev >= 0:
            sup_by_eval[ev].append(sc.strip().split('/')[-1])
    scene_classes = defaultdict(list)
    for ev, scs in sup_by_eval.items():
        for s in scs:
            scene_classes[s].append(ev)
    need = sorted(scene_classes.keys())
    print(f"[proto] {len(need)} unique support scenes for {len(sup_by_eval)} novel classes")
    proto_sum = np.zeros((P, 512), np.float64); proto_cnt = np.zeros(P, np.float64)
    for i, s in enumerate(need):
        sc = os.path.join(train_root, s)
        if not os.path.isdir(sc):
            print(f"  [miss] {s}"); continue
        coord = np.load(os.path.join(sc, 'coord.npy')).astype(np.float32)
        color = np.load(os.path.join(sc, 'color.npy')).astype(np.float32)
        seg = np.load(os.path.join(sc, 'segment200.npy')).reshape(-1).astype(np.int64)
        cc, cn = center_color(coord, color)
        _, _, feat = scores_feats_predict(vlm, vlm_cfg, cc, cn)
        for ev in scene_classes[s]:
            tid = names200.index(eval_names[ev])
            m = seg == tid
            if m.any():
                proto_sum[eid_to_col[ev]] += feat[m].sum(0); proto_cnt[eid_to_col[ev]] += m.sum()
        if (i + 1) % 25 == 0:
            print(f"  proto {i+1}/{len(need)}")
    proto = proto_sum / np.maximum(proto_cnt[:, None], 1.0)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-6)
    have_proto = proto_cnt > 0
    print(f"[proto] built {int(have_proto.sum())}/{P} novel prototypes")

    # ---- query (dev) scenes: cache per-point score/sparse/proto-sim tensors once ----
    scenes = [s for s in args.scenes.split(',') if s] or \
             [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.frames_root, '*')))]
    cache = []
    for si, scene in enumerate(scenes):
        scd = os.path.join(args.data_root, scene); sf = os.path.join(args.frames_root, scene)
        if not (os.path.isdir(scd) and os.path.isdir(os.path.join(sf, 'sam3_labels'))):
            print(f"  [skip {scene}] missing pointcloud or sam3_labels"); continue
        coord = np.load(os.path.join(scd, 'coord.npy')).astype(np.float32)
        color = np.load(os.path.join(scd, 'color.npy')).astype(np.float32)
        seg = np.load(os.path.join(scd, 'segment200.npy')).reshape(-1).astype(np.int64)
        cc, cn = center_color(coord, color)
        scores, conf, feat = scores_feats_predict(vlm, vlm_cfg, cc, cn)   # [N,57],[N],[N,512]
        bs, be = lift_sparse(coord, sf, novel_eval_ids, 1)               # cross-view agreement + novel id
        cos_proto = feat @ proto.T                                       # [N,P] cos(phi, q_n)
        cos_proto[:, ~have_proto] = -1.0                                # classes w/o support: no boost
        gt = np.where((seg >= 0) & (seg < len(names200)),
                      raw_to_eval[np.clip(seg, 0, len(names200) - 1)], -1)
        cache.append(dict(scores=scores.astype(np.float32), bs=bs, be=be,
                          cos_proto=cos_proto.astype(np.float32), gt=gt, valid=gt >= 0))
        print(f"  [{si+1}/{len(scenes)}] {scene}: {len(gt)} pts")
    if not cache:
        print("no scenes cached; abort"); return
    S = len(cache)

    def dense_from_scores(scores):
        return scores.argmax(1).astype(np.int64)

    def consistency_fuse(dense, bs, be, vt, sim=None, smin=None):
        """Overwrite dense with the lifted novel id where cross-view agreement clears vt
        (and, for L1, where prototype similarity clears smin)."""
        fused = dense.copy()
        take = bs >= vt
        if sim is not None and smin is not None:
            take = take & (sim >= smin)
        fused[take] = be[take]
        return fused

    # support-free reference shared by both loci: open-vocab dense (alpha=0) + vt consistency fusion
    base_dense = [dense_from_scores(s['scores']) for s in cache]
    base_fused_iu = []
    for k, s in enumerate(cache):
        f0 = consistency_fuse(base_dense[k], s['bs'], s['be'], args.vt)
        base_fused_iu.append(per_class_iu(f0, s['gt'], s['valid'], NC))
    agg_i = np.sum([x[0] for x in base_fused_iu], 0); agg_u = np.sum([x[1] for x in base_fused_iu], 0)
    base_b, base_n = miou(agg_i, agg_u, BASE_IDX), miou(agg_i, agg_u, NOVEL_IDX)
    print(f"\n=== SUPPORT-FREE REFERENCE (open-vocab dense + vt={args.vt} consistency) over {S} scenes ===")
    print(f"  base {base_b:.2f} | novel {base_n:.2f} | HM {hm(base_b, base_n):.2f}")
    print(f"  pre-committed null rule: a locus is NULL iff its 95% CI on (novel - reference) contains 0.\n")

    # ---------- L1: fusion-arbitration metric gate ----------
    if args.mode in ('gate', 'both'):
        print("--- L1  FUSION ARBITRATION (metric gate on lifted votes) ---")
        for smin in [float(x) for x in args.sim_sweep.split(',')]:
            iu_list = []
            for k, s in enumerate(cache):
                sim = np.full(len(s['be']), -1.0, np.float32)
                for e in novel_eval_ids:
                    if not have_proto[eid_to_col[e]]:
                        continue
                    m = s['be'] == e
                    if m.any():
                        sim[m] = s['cos_proto'][m, eid_to_col[e]]
                fused = consistency_fuse(base_dense[k], s['bs'], s['be'], args.vt, sim, smin)
                iu_list.append(per_class_iu(fused, s['gt'], s['valid'], NC))
            ai = np.sum([x[0] for x in iu_list], 0); au = np.sum([x[1] for x in iu_list], 0)
            b, n = miou(ai, au, BASE_IDX), miou(ai, au, NOVEL_IDX)
            tag = "support-free" if smin < 0 else "with-support"
            if smin < 0:
                print(f"  {tag} sim>={smin:<5} base {b:.2f} | novel {n:.2f} | HM {hm(b,n):.2f}  (reference)")
            else:
                d, lo, hi = bootstrap_delta(iu_list, base_fused_iu, NOVEL_IDX, args.bootstrap, rng)
                null = "NULL" if lo <= 0 <= hi else "**non-null**"
                print(f"  {tag} sim>={smin:<5} base {b:.2f} | novel {n:.2f} | HM {hm(b,n):.2f}  "
                      f"dNovel {d:+.2f} [{lo:+.2f},{hi:+.2f}]  {null}")

    # ---------- L2: prototypical dense-logit fusion ----------
    if args.mode in ('logit_fusion', 'both'):
        print("\n--- L2  DENSE CLASSIFICATION (prototypical logit fusion, then vt consistency) ---")
        for a in [float(x) for x in args.alpha_sweep.split(',')]:
            iu_dense = []; iu_fused = []
            for k, s in enumerate(cache):
                sc = s['scores'].copy()
                col = np.array(novel_eval_ids)
                sc[:, col] = (1 - a) * sc[:, col] + a * logit_scale * s['cos_proto']  # blend novel cols
                dense_a = dense_from_scores(sc)
                fused_a = consistency_fuse(dense_a, s['bs'], s['be'], args.vt)
                iu_dense.append(per_class_iu(dense_a, s['gt'], s['valid'], NC))
                iu_fused.append(per_class_iu(fused_a, s['gt'], s['valid'], NC))
            adi = np.sum([x[0] for x in iu_dense], 0); adu = np.sum([x[1] for x in iu_dense], 0)
            afi = np.sum([x[0] for x in iu_fused], 0); afu = np.sum([x[1] for x in iu_fused], 0)
            dn = miou(adi, adu, NOVEL_IDX); fb, fn = miou(afi, afu, BASE_IDX), miou(afi, afu, NOVEL_IDX)
            if a == 0.0:
                print(f"  a=0.00 (support-free)  dense-novel {dn:.2f} | fused base {fb:.2f} novel {fn:.2f} HM {hm(fb,fn):.2f}  (reference)")
            else:
                d, lo, hi = bootstrap_delta(iu_fused, base_fused_iu, NOVEL_IDX, args.bootstrap, rng)
                null = "NULL" if lo <= 0 <= hi else "**non-null**"
                print(f"  a={a:<4} (with-support) dense-novel {dn:.2f} | fused base {fb:.2f} novel {fn:.2f} HM {hm(fb,fn):.2f}  "
                      f"dNovel {d:+.2f} [{lo:+.2f},{hi:+.2f}]  {null}")

    print("\n>>> Paper claim holds iff every with-support row is NULL (CI brackets 0). A non-null,")
    print("    positive dNovel would mean support DOES help and the open-vocab framing needs revisiting.")


if __name__ == '__main__':
    main()
