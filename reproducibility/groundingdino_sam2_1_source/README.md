# GroundingDINO + SAM 2.1 diagnostic

This folder contains the five-scene source-independence diagnostic and agreement-reliability analysis reported in `main.tex`.

## Recorded results

| Method | Base mIoU | Novel mIoU | HM | Correction coverage |
| --- | ---: | ---: | ---: | ---: |
| Dense only | 32.49 | 15.19 | 20.70 | 0.00% |
| Direct correction | 29.44 | 12.78 | 17.82 | 21.83% |
| Verified, threshold 0.30 | 29.87 | 13.36 | 18.46 | 19.07% |
| Verified, threshold 0.40 | 30.17 | 13.67 | 18.82 | 12.65% |
| Verified, threshold 0.50 | 30.25 | 13.68 | 18.84 | 12.49% |
| Verified, threshold 0.60 | 32.36 | 15.04 | 20.54 | 5.41% |
| Verified, threshold 0.70 | 32.46 | 15.61 | 21.08 | 3.85% |

The threshold 0.50 is the pre-specified primary comparison. The 0.70 result is sensitivity analysis, not a replacement operating point. The sparse source does not exceed dense-only HM at the primary threshold; the diagnostic supports only a modest verified-over-direct improvement on these five scenes.

The evaluation code reads RegionPLC caches, ScanNet200 labels and frames, and generated GroundingDINO + SAM 2.1 masks. These inputs and model weights are not included because they are large and/or governed by third-party terms. The scripts depend on the included `rcasa_3d` support modules. Set `PEERJ_EXPERIMENT_ROOT` to the parent directory containing `3D-RL`, `VisualPromptGFSS`, and `datasets`; override individual locations with `PEERJ_RL_ROOT`, `PEERJ_VISUALPROMPT_ROOT`, or `PEERJ_SCANNET200_ROOT` as needed. The scene-generation wrapper also accepts `PEERJ_DOCKER_RL_ROOT` and `PEERJ_HOST_RL_ROOT` for path translation.
