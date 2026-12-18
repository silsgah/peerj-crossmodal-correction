"""
ScanNet++ STEP 2, Stage 1: precompute SAM3-PCS novel masks on the posed DSLR frames for the
ScanNet++ GFS-PCS split (12 base / 18 novel). ScanNet++ sibling of gen_sam3_pc_masks.py.

Same SAM3 logic as ScanNet200; ONLY the class metadata and the frame paths change:
  scannet200_constants -> top100   (CLASS_LABELS_BASE=12, CLASS_LABELS_BASE_NOVEL=30 -> novel=18)
  eval index = len(base) + position in novel = 12..29   (0 = no novel concept; identical encoding)
  <scene>/color/*.jpg            -> <scene>/dslr/resized_undistorted_images/*.JPG
  writes <scene>/sam3_labels/    -> writes <scene>/dslr/sam3_labels/

We use the *undistorted* DSLR images (PINHOLE, zero distortion) so the projection in
sam3_lift_eval_scannetpp.py is a plain pinhole lookup -- verified aligned to the GFS-VL mesh
frame by scannetpp_align_probe.py (no applied_transform; points trace the scene geometry).

Run (cloudspace; SAM3 via the openvgfss torch-compat shim):
  python gen_sam3_pp_masks.py --gfsvl_dir .../GFS-VL \
    --pp_raw_root .../cgs3d/data/scannetpp_raw/data \
    --openvgfss_dir .../openvgfss/openvgfss --scenes 09c1414f1b \
    --concepts "sink,bottle,trash can,book,shelf,bag,paper" --confidence 0.3 --frame_skip 20
"""
import os, sys, glob, time, argparse
import numpy as np
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--gfsvl_dir', required=True)
    p.add_argument('--pp_raw_root', required=True,
                   help='holds <scene>/dslr/resized_undistorted_images/*.JPG; writes <scene>/dslr/sam3_labels/')
    p.add_argument('--openvgfss_dir', required=True, help='dir holding sam_backend.py (.../openvgfss/openvgfss)')
    p.add_argument('--scenes', default='', help='comma-separated; empty = all under pp_raw_root')
    p.add_argument('--concepts', default='', help='comma-separated novel class names to prompt; empty = all 18 novel')
    p.add_argument('--confidence', type=float, default=0.3, help='SAM3 confidence_threshold (0.05 over-fires; try 0.2-0.4)')
    p.add_argument('--frame_skip', type=int, default=1, help='use every Nth DSLR frame')
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def best_mask(sam, prompt, conf):
    cands = sam.predict_text_concept(prompt, confidence_threshold=conf)
    if not cands:
        return None, 0.0
    def sc(c): return float(getattr(c, 'score', getattr(c, 'confidence', 0.0)) or 0.0)
    b = max(cands, key=sc)
    m = getattr(b, 'mask', None)
    return (np.asarray(m).astype(bool), sc(b)) if m is not None else (None, 0.0)


def main():
    args = parse_args()
    # novel classes + their eval indices (mirror top100 in regionplc_dense_eval_scannetpp.py)
    sys.path.insert(0, os.path.join(args.gfsvl_dir,
        "pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark"))
    import top100 as C
    base = list(C.CLASS_LABELS_BASE)                                # 12
    novel = [c for c in C.CLASS_LABELS_BASE_NOVEL if c not in set(base)]  # 18
    eval_of = {nm: len(base) + j for j, nm in enumerate(novel)}     # name -> eval index (12..29)
    if args.concepts:
        want = [c.strip() for c in args.concepts.split(',') if c.strip()]
        unknown = [n for n in want if n not in eval_of]
        if unknown:
            print(f"[warn] ignoring non-novel concepts: {unknown}")
        novel_prompts = [(eval_of[n], n) for n in want if n in eval_of]
    else:
        novel_prompts = [(eval_of[n], n) for n in novel]
    print(f"[setup] prompting {len(novel_prompts)} novel concepts; eval-index encoded (12..29)")

    # SAM3 backend (package import, identical to gen_sam3_pc_masks.py)
    pkg_dir = args.openvgfss_dir.rstrip('/')
    parent, pkg = os.path.split(pkg_dir)
    sys.path.insert(0, parent)
    SAMBackend = __import__(f'{pkg}.sam_backend', fromlist=['SAMBackend']).SAMBackend
    sam = SAMBackend(sam_version="sam3")

    scenes = [s for s in args.scenes.split(',') if s] or \
             [os.path.basename(p) for p in sorted(glob.glob(os.path.join(args.pp_raw_root, '*')))]

    sam_t = 0.0; n_done = 0                                       # SAM3 timing for the runtime table
    for scene in scenes:
        cdir = os.path.join(args.pp_raw_root, scene, 'dslr', 'resized_undistorted_images')
        odir = os.path.join(args.pp_raw_root, scene, 'dslr', 'sam3_labels')
        os.makedirs(odir, exist_ok=True)
        imgs = sorted(glob.glob(os.path.join(cdir, '*.JPG')) + glob.glob(os.path.join(cdir, '*.jpg'))
                      + glob.glob(os.path.join(cdir, '*.png')))
        imgs = imgs[::max(1, args.frame_skip)]
        if not imgs:
            print(f"[skip {scene}] no DSLR frames in {cdir}"); continue
        print(f"[{scene}] {len(imgs)} frames -> {odir}")
        for ip in imgs:
            name = os.path.splitext(os.path.basename(ip))[0]
            out = os.path.join(odir, f'{name}.png')
            if os.path.exists(out) and not args.overwrite:
                continue
            img = Image.open(ip).convert('RGB'); W, H = img.size
            t0 = time.time()                                      # SAM3: set_image + all novel prompts
            sam.set_image(np.array(img))
            label = np.zeros((H, W), np.uint16)
            best = np.zeros((H, W), np.float32)
            for eidx, prompt in novel_prompts:
                m, s = best_mask(sam, prompt, args.confidence)
                if m is None or s <= 0:
                    continue
                if m.shape != (H, W):
                    m = np.asarray(Image.fromarray(m).resize((W, H), Image.NEAREST)).astype(bool)
                win = m & (s > best)
                label[win] = eidx; best[win] = s
            sam_t += time.time() - t0; n_done += 1
            Image.fromarray(label).save(out)
        print(f"[{scene}] done.")
    if n_done:
        print(f"\n[timing] SAM3 concept inference: {sam_t/n_done:.3f} s/frame over {n_done} frames "
              f"({len(novel_prompts)} novel prompts/frame)")
    print("\nStage 1 done. Run sam3_lift_eval_scannetpp.py (Stage 2) over the same scenes.")


if __name__ == '__main__':
    main()
