# PeerJ Computer Science submission materials

This repository contains the current PeerJ-format manuscript, figures, bibliography, and experiment reproducibility records. The original IVC manuscript files were kept unchanged in the private thesis workspace.

## Target journal

The intended venue is **PeerJ Computer Science**. This paper is a computer-vision / 3D-segmentation methods study, so it fits the computer-science title rather than PeerJ's Life & Environment journal. See the [PeerJ Computer Science journal page](https://peerj.com/computer-science/) and [publisher description of its scope](https://newsroom.taylorandfrancisgroup.com/peerj-joins-taylor-francis/).

## Files

- `main.tex` — manuscript adapted from the current IVC source to the PeerJ/Overleaf LaTeX class.
- `wlpeerj.cls` — PeerJ/Overleaf class (v1.2), included for local compilation.
- `lib.bib` — manuscript bibliography.
- `fig/` — figures referenced by the manuscript.

## Template provenance

The layout follows the PeerJ LaTeX template maintained by Overleaf and PeerJ: <https://www.overleaf.com/latex/templates/latex-template-for-peerj-journal-submissions/ptdwfrqxqzbn>. The downloaded class source is the v1.2 `wlpeerj.cls` supplied in the R/rticles template archive, whose header attributes it to Overleaf. The Overleaf template page describes its license as CC BY 4.0 and notes that its last update was several years ago; check PeerJ's current author instructions before final submission.

## Changes in this working copy

- Converted the Elsevier `elsarticle` front matter to the PeerJ author, affiliation, corresponding-author, and abstract format.
- Corrected the strongest pose perturbation from 2.5 degrees to 2.0 degrees to match `eval_pose_robustness.py` and `pose_robustness_full312.log` in the old Lightning Studio.
- Added the 10,000-resample paired scene-bootstrap interval [4.98, 6.22] HM points to the ScanNet200 direct-versus-verified result.
- Added GeoOpen3D (2026) to related work and a separately labeled table of published ScanNet200 open-vocabulary results from RegionPLC, Mosaic3D, MPEC, and UniM-OV3D. The manuscript explains that these use different protocols and are context, not direct numerical comparisons to the GFS-PCS evaluation.
- Added the zero-shot OpenScene result reported by GFS-VL on the matching ScanNet200 GFS-PCS benchmark. Marked GFS-VL and HOP3D values as 5-shot references; the proposed pipeline uses no few-shot support.
- Changed bibliography formatting from Elsevier numeric style to the PeerJ template's author-year style.

## Author information still to confirm before submission

- Confirm the corresponding-author email and affiliation details.
- The public repository URL is now included in the manuscript; select a code license and consider archiving a version with a DOI before submission.
- Complete PeerJ's required author contribution, funding, competing-interest, and other declarations in the submission system/manuscript.

## Availability statement status

The public release is at [github.com/silsgah/peerj-crossmodal-correction](https://github.com/silsgah/peerj-crossmodal-correction). It includes the manuscript, evaluation scripts, and saved output records in `reproducibility/`. Reported values were checked against the current PeerJ claims; Studio originals were left unchanged and no experiments were rerun. Large precomputed caches, ScanNet data, and model checkpoints are not included. Authored Python and shell code is under MIT (`LICENSE-MIT.txt`); manuscript text, author-created documentation, logs, and result summaries are under CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). The mixed ScanNet++ cross-fit notebook is dual-licensed under both. Third-party material, including the PeerJ class file and dataset-derived content, remains subject to its own terms. A DOI archive of a frozen release would make the citation more durable.
