# ScanNet200 robustness and matched comparisons

This folder contains evaluation scripts and saved outputs for the ScanNet200 robustness and same-input comparisons reported in `main.tex`.

## Recorded results

- Same-input comparison: dense RegionPLC HM 31.56, direct overwrite HM 28.04, and verified correction HM 33.68 (base mIoU 46.44, novel mIoU 26.42).
- Paired scene-bootstrap interval for verified minus direct overwrite: +5.63 HM points, 95% CI [+4.98, +6.22] over 10,000 resamples.
- At 5 cm z-buffer tolerance, HM is 33.69 and 2.55% of point-view correspondences are removed.
- With 25% of views retained, HM is 32.09, compared with 33.68 using all views and 31.56 for the dense baseline.
- Under the strongest tested pose perturbation (5 cm, 2 degrees), HM is 33.02 +/- 0.06 across three seeds.

## Reproduction requirements

Re-running requires ScanNet200 data, model checkpoints, precomputed caches, RGB frames, camera metadata, SAM 3 masks, and the associated software environment. These inputs are not included and must be obtained under their respective terms. The saved logs document the reported evaluations.
