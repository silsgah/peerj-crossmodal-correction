# ScanNet200 robustness and matched-control records

This folder preserves the five evaluation scripts and their recorded outputs used for the ScanNet200 robustness and same-input comparisons reported in `PeerJ/main.tex`. The files were copied from the verified old Lightning Studio at:

`/teamspace/studios/this_studio/VisualPromptGFSS/rcasa/experiments/accv_rebuttal/`

The Studio originals were left unchanged. No evaluation was rerun during this copy.

## Included records

| Script | Saved output | What it records |
| --- | --- | --- |
| `eval_same_input_baseline.py` | `same_input_full312.log` | Dense-only, direct overwrite, and fixed cross-view agreement thresholds over 312 ScanNet200 validation scenes |
| `bootstrap_same_input.py` | `same_input_bootstrap_full312.log` | Paired scene bootstrap intervals and differences for the same-input comparison |
| `eval_occlusion_zbuffer.py` | `occlusion_zbuffer_full312.log` | Explicit geometry z-buffer visibility at 2, 5, and 10 cm tolerances |
| `eval_missing_views.py` | `missing_views_full312.log` | Deterministic nested view retention at 100%, 75%, 50%, and 25% |
| `eval_pose_robustness.py` | `pose_robustness_full312.log` | Three-seed camera-pose perturbations through 5 cm and 2 degrees |

## Values checked against the manuscript

- Same-input ScanNet200 comparison: dense HM 31.56, direct overwrite HM 28.04, and verified correction HM 33.68 (base 46.44, novel 26.42).
- Paired scene-bootstrap interval for verified minus direct overwrite: +5.63 HM points, 95% CI [+4.98, +6.22].
- At the 5 cm z-buffer tolerance, HM is 33.69; 2.55% of the original point-view correspondences are removed.
- With 25% of views retained, HM is 32.09, compared with 33.68 using all views and 31.56 for the dense baseline.
- Under the strongest tested pose perturbation (5 cm, 2 degrees), HM is 33.02 +/- 0.06 across three seeds.

These values match the corresponding claims in the current PeerJ draft. The 2 degree pose setting is the value in both the saved script and completed log. The public release is `https://github.com/silsgah/peerj-crossmodal-correction`.

## Reproduction limits

The scripts take a local `--root` containing the precomputed evaluation assets. This folder does not contain ScanNet data, model checkpoints, dense prediction caches, RGB frames, camera metadata, or SAM 3 mask files. Those assets are governed by their own access terms and are not copied here. Therefore this is a preserved record bundle rather than a self-contained runnable release. Document the expected input directory layout, required software versions, and permitted download sources before claiming independent end-to-end reproducibility.
