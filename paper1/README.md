# Paper 1: Hidden Cost of Correction

*Hidden Cost of Correction: How Update Rules Shape Global Preservation in Click-Based
Interactive Image Segmentation.* Submitted to IEEE Access. Preprint: arXiv (link to be added).

Each starting mask is a ground-truth mask with **one** injected error (missing region, extra
region, inward or outward boundary shift; 5% or 10% of the object area). A simulated user
corrects it with up to five clicks inside the error. We measure how much of the error is
fixed, the damage done outside it, and whether the final mask ends worse than it started.
Models: RITM, and FocalClick as released (`native`) and with a local-only update rule
(`always`: the previous mask is kept outside the focus crop from the first click).

## Quick check (no GPU, no datasets)

The run results are included, so the statistics can be recomputed directly:

    cd paper1
    pip install -r ../requirements.txt
    python scripts/analyze_study.py --manifest manifest.csv --out analysis

This rebuilds `analysis/cases.csv` (3,879 starting masks x 3 configurations) and the tables.
For example, on DAVIS with 5% errors the share of cases ending worse than they started is
69% (RITM), 84% (FocalClick as released) and 32% (FocalClick, local-only update).
Add `--davis-images <DAVIS image folder>` to cluster DAVIS frames by video sequence, as in the paper.

## Full rerun

Requirements:
* Python 3.10, PyTorch 2.5 (a CUDA GPU is optional).
* RITM: https://github.com/SamsungLabs/ritm_interactive_segmentation,
  checkpoint `coco_lvis_h18_itermask.pth`.
* ClickSEG (FocalClick): https://github.com/XavierCHEN34/ClickSEG,
  checkpoint HRNet-18s S2 trained on COCO+LVIS.
* GrabCut, Berkeley and DAVIS in the versions distributed with RITM.

Copy `scripts/` into the RITM folder, and `run_ritm.py` also into the ClickSEG folder, so that
`isegm` can be imported. Edit the folder paths at the top of the `.bat` files.

| Step | Command | Output |
|---|---|---|
| Starting masks + RITM | `run_grabcut_v2.bat`, `run_dataset.bat NAME IMG GT` | `m0_*`, `ritm_*_main`, `_replay`, `_respect` |
| FocalClick | `run_focal_dataset.bat NAME IMG` (`focal_pilot.bat` for GrabCut) | `focal_*_native_*`, `focal_*_always_*` |
| Statistics, Tables | `python analyze_study.py --manifest manifest.csv --out analysis` | `cases.csv`, `models.csv`, ... |
| Boundary vs region damage | `python analyze_damage.py --m0 ... --main ... --ceiling ... --out damage_split.csv` | `damage_split.csv` |
| Figs 1, 3, 4, 5 | `python make_figures.py --cases analysis/cases.csv --replay ... --out figures` | `figures/` |
| Figs 2, 6, 7 | `python render_cases.py errors ...` / `render_cases.py strips ...` | `figures/` |

Frozen settings: anchor none, zoom-in off, horizontal flip on, at most 5 clicks, stop once 95%
of the target error is fixed. Starting-mask generator version `m0gen-0.2`.

## Data

* `data/m0_v2/` (GrabCut), `data/m0_Berkeley/`, `data/m0_DAVIS/`: `cases.csv` (every
  generated case), `images.csv` (image checks and covariates), `params.json` (generator settings).
* `data/results/`: `results.csv` of every run in `manifest.csv`, named after its run folder
  (`main` = correction run, `replay` = the same clicks replayed from the ground truth).
* The starting masks themselves (PNG) are attached as a zip to the GitHub release of this paper
  and archived with it on Zenodo.

## Citation

To be added after publication.
