"""
Stage 1 (OPTION A, per-concept) for the label-free-reward paper.

For each posed RGB frame, run SAM3 promptable-concept-seg for EVERY ScanNet200 concept and store
the per-concept binary mask separately (packed bits), rather than collapsing to a single argmax
label map. This is what makes the per-point per-concept agreement s_i(n) SEPARABLE: with an argmax
label map, s_i(n) would depend on which other concepts were prompted (they compete pixel-wise);
with per-concept masks it does not, so the cache is vocabulary-invariant and additive
(option b's argmax coupling was rejected -- no shortcuts).

Canonical concept id space = ScanNet200 CLASS_LABELS_200 (index = concept id, 0..199). Prompting a
subset via --concepts only fills a subset of that space; the ids are unchanged, so extending to the
full 200 later is purely additive.

Per frame we write <masks_root>/<scene>/<frame>.npz:
  concept_ids  int16 (K,)              present concepts (SAM3 returned a mask, score>0)
  masks        uint8 (K, ceil(H*W/8))  np.packbits of each concept's UNION mask (all instances)
  scores       float32 (K,)            max SAM3 confidence for that concept
  H, W         int
The union over instances answers "where is concept n in this view" (a concept may appear as
several objects). Absent concepts are simply not stored (sparse).

Output goes to a SEPARATE --masks_root (default ./masks), never into --frames_root, so the shared
extracted frames stay read-only and the ACCV argmax masks under cgs3d/ are untouched.

Run (GPU box; SAM3 via the openvgfss shim):
  python gen_sam3_pc_masks.py --gfsvl_dir $G/GFS-VL --frames_root $D/frames2d \
    --openvgfss_dir $O/openvgfss/openvgfss --masks_root ./masks \
    --scenes scene0011_00 --confidence 0.2      # (no --concepts => all 200)
"""
import os
import sys
import glob
import argparse

import numpy as np
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gfsvl_dir', required=True, help='GFS-VL root (for scannet200_constants).')
    p.add_argument('--frames_root', required=True, help='<scene>/color/*.jpg here (read-only).')
    p.add_argument('--masks_root', default='masks', help='per-concept masks written to <masks_root>/<scene>/.')
    p.add_argument('--openvgfss_dir', required=True, help='dir holding sam_backend.py.')
    p.add_argument('--scenes', default='', help='comma-separated; empty = all under frames_root.')
    p.add_argument('--concepts', default='',
                   help='comma-separated ScanNet200 names to prompt; empty = ALL 200 (option A).')
    p.add_argument('--confidence', type=float, default=0.2, help='SAM3 confidence_threshold.')
    p.add_argument('--frame_skip', type=int, default=1, help='use every Nth color frame.')
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def concept_union_mask(sam, prompt, conf):
    """UNION of all SAM3 instance masks for a concept above confidence (a concept can appear as
    several objects). Returns (bool HxW or None, max_score)."""
    cands = sam.predict_text_concept(prompt, confidence_threshold=conf)
    if not cands:
        return None, 0.0

    def sc(c):
        return float(getattr(c, 'score', getattr(c, 'confidence', 0.0)) or 0.0)

    union, best = None, 0.0
    for c in cands:
        m = getattr(c, 'mask', None)
        if m is None:
            continue
        m = np.asarray(m).astype(bool)
        union = m if union is None else (union | m)
        best = max(best, sc(c))
    return union, best


def concept_vocab(gfsvl_dir):
    sys.path.insert(0, os.path.join(
        gfsvl_dir, "pointcept/datasets/preprocessing/scannet/meta_data"))
    import scannet200_constants as C
    return list(C.CLASS_LABELS_200)                    # index = canonical concept id (0..199)


def main():
    args = parse_args()
    names = concept_vocab(args.gfsvl_dir)
    name_to_id = {n: i for i, n in enumerate(names)}
    if args.concepts:
        want = [c.strip() for c in args.concepts.split(',') if c.strip()]
        prompts = [(name_to_id[n], n) for n in want if n in name_to_id]
        missing = [n for n in want if n not in name_to_id]
        if missing:
            print(f"[warn] not in ScanNet200 vocab, ignored: {missing}")
    else:
        prompts = list(enumerate(names))               # ALL 200 (option A)
    print(f"[setup] prompting {len(prompts)} concepts over the ScanNet200 id space")

    # SAM3 backend (package import, matching the validated shim).
    pkg_dir = args.openvgfss_dir.rstrip('/')
    parent, pkg = os.path.split(pkg_dir)
    sys.path.insert(0, parent)
    SAMBackend = __import__(f'{pkg}.sam_backend', fromlist=['SAMBackend']).SAMBackend
    sam = SAMBackend(sam_version="sam3")

    scenes = [s for s in args.scenes.split(',') if s] or \
             [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.frames_root, '*')))]

    for scene in scenes:
        cdir = os.path.join(args.frames_root, scene, 'color')
        odir = os.path.join(args.masks_root, scene)
        os.makedirs(odir, exist_ok=True)
        imgs = sorted(glob.glob(os.path.join(cdir, '*.jpg')) + glob.glob(os.path.join(cdir, '*.png')))
        imgs = imgs[::max(1, args.frame_skip)]
        if not imgs:
            print(f"[skip {scene}] no color frames in {cdir}")
            continue
        print(f"[{scene}] {len(imgs)} frames x {len(prompts)} concepts -> {odir}")
        for ip in imgs:
            name = os.path.splitext(os.path.basename(ip))[0]
            out = os.path.join(odir, f'{name}.npz')
            if os.path.exists(out) and not args.overwrite:
                continue
            img = Image.open(ip).convert('RGB')
            W, H = img.size
            sam.set_image(np.array(img))
            cids, packed, scores = [], [], []
            for cid, prompt in prompts:
                m, s = concept_union_mask(sam, prompt, args.confidence)
                if m is None or s <= 0:
                    continue
                if m.shape != (H, W):
                    m = np.asarray(Image.fromarray(m).resize((W, H), Image.NEAREST)).astype(bool)
                cids.append(cid)
                packed.append(np.packbits(m.reshape(-1)))
                scores.append(s)
            np.savez_compressed(
                out,
                concept_ids=np.asarray(cids, np.int16),
                masks=np.asarray(packed, np.uint8) if packed else np.zeros((0, (H * W + 7) // 8), np.uint8),
                scores=np.asarray(scores, np.float32),
                H=np.int64(H), W=np.int64(W),
            )
        print(f"[{scene}] done.")
    print("\nStage 1 (per-concept) done. Run cache_pipeline_outputs.py (Stage 2) over the same scenes.")


if __name__ == '__main__':
    main()
