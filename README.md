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

## Availability

The public release is at [github.com/silsgah/peerj-crossmodal-correction](https://github.com/silsgah/peerj-crossmodal-correction). It includes the manuscript, evaluation scripts, and saved output records in `reproducibility/`. Large precomputed caches, ScanNet data, and model checkpoints are not included; these inputs must be obtained under their respective terms. Authored Python and shell code is under MIT (`LICENSE-MIT.txt`); manuscript text, author-created documentation, logs, and result summaries are under CC BY 4.0 (`LICENSE-CC-BY-4.0.txt`). The mixed ScanNet++ cross-fit notebook is dual-licensed under both. Third-party material, including the PeerJ class file and dataset-derived content, remains subject to its own terms.
