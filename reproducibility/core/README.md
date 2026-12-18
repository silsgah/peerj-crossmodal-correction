# Core evaluation code

This folder contains the principal RegionPLC/SAM 3-to-3D evaluation and cache scripts plus the small `rcasa_3d` support package used by them. The scripts were copied from the second verified Lightning Studio; the originals were not edited. See the three experiment-specific READMEs beside the saved records for the exact results they support.

## Contents

- `3d_rl/`: ScanNet200 and ScanNet++ RegionPLC evaluation, SAM 3 mask generation/lifting, cache construction, and few-shot support evaluation scripts. The two environment shell files are configuration references from the Studio, not a one-click installer.
- `rcasa_3d/`: local evaluation helpers imported by the scripts.

## Inputs and portability

The copied scripts use Studio-specific paths and require the RegionPLC/SAM 3 software stack, `rcasa_3d` modules, ScanNet200/ScanNet++ data, model checkpoints, and large precomputed caches. None of the datasets, checkpoints, or caches are included. The main probability cache alone occupied about 14 GB in the Studio. Before an independent rerun, configure paths for the local environment, obtain the underlying datasets and weights under their own terms, and follow the environment notes. The saved logs and compact summaries in the experiment folders document the reported numbers without redistributing these large inputs.
