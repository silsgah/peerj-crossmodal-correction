# GroundingDINO + SAM 2.1 source diagnostic

This folder contains the five-scene source-independence diagnostic and agreement reliability analysis used by the current PeerJ draft. Files were copied read-only from the second Lightning Studio, under `3D-RL/journal_ivc/`; Studio originals were left unchanged and no experiment was rerun.

## Included

- `eval_gsam2_consensus5.py` and its saved text/JSON outputs compare dense-only, direct correction, and fixed cross-view thresholds.
- `analyze_gsam2_agreement_reliability5.py` and its saved text/JSON outputs report proposal precision and correction outcomes by agreement bin.
- `gsam2_source_indep5_scenes.txt` records the five scenes used.
- `run_gsam2_scene.py` and `gen_gsam2_sourceindep5_scene0011_00.py` preserve the Studio's mask-generation helper and template.

## Values checked against the manuscript

- Five-scene direct correction: 29.44 base, 12.78 novel, 17.82 HM.
- At the pre-specified agreement threshold of 0.50: 30.25 base, 13.68 novel, 18.84 HM; coverage 12.49%.
- The reliability record covers 906,017 points, 197,747 sparse proposals, and 175,518 candidates with valid labels. Proposal precision rises from 6.14% in the lowest populated agreement bin to 17.48% in the highest; damage is not monotonic.

These match the corresponding current PeerJ claims.

## Reproduction limits

The evaluation code reads a RegionPLC cache, ScanNet200 labels and frames, and generated GroundingDINO+SAM 2.1 mask files. Those data, caches, masks, and model weights are not included because they are large and/or governed by third-party terms. The preserved scripts contain Studio-specific paths and rely on the included `rcasa_3d` support modules; a portable path configuration, environment instructions, and permitted input access instructions are still needed for independent reruns. The public release containing this material is `https://github.com/silsgah/peerj-crossmodal-correction`.
