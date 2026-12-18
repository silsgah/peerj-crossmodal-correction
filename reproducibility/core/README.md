# Evaluation code

This folder contains scripts and support modules for the RegionPLC/SAM 3 evaluations, including ScanNet200 and ScanNet++ evaluation, mask generation and lifting, cache construction, and few-shot support analyses.

The scripts require the corresponding RegionPLC and SAM 3 software dependencies, benchmark data, model checkpoints, and precomputed caches. These large inputs are not included and must be obtained under their respective terms. Set `PEERJ_VISUALPROMPT_ROOT` to the local VisualPromptGFSS checkout when using the RCASA evaluators; the dense-only scripts accept their data and model paths as command-line arguments. Environment files are configuration references and may require adaptation before use.
