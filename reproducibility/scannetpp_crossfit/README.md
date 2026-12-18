# ScanNet++ cross-fit record

This folder preserves `Untitled2.ipynb` from `/teamspace/studios/this_studio/` as `scannetpp_crossfit.ipynb`, together with the two ScanNet++ cache-preparation scripts and the saved cache diagnostic log from `VisualPromptGFSS/rcasa/experiments/accv_rebuttal/`. The Studio originals were left unchanged; nothing was rerun.

The notebook output reports the two-fold cross-fitted evaluation as base mIoU 31.81, novel mIoU 32.20, and HM 32.00. It also records the dense reference (32.10 / 16.16 / 21.50) and the fixed-threshold comparison. These match the corresponding ScanNet++ values in the current PeerJ draft.

The saved cache log is a cache diagnostic, not the cross-fit result log; the cross-fit result is preserved in the notebook output. Re-running the notebook requires the cached ScanNet++ scene assets and environment used in the Studio. This folder does not include the ScanNet++ data, model checkpoints, or caches.
