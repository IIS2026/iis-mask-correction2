# Paper 1: Hidden Cost of Correction

*Hidden Cost of Correction: How Update Rules Shape Global Preservation in Click-Based
Interactive Image Segmentation.* Submitted to IEEE Access. Preprint: arXiv (link to be added).

Each starting mask is a ground-truth mask with **one** injected error (missing region, extra
region, inward or outward boundary shift; 5% or 10% of the object area). A simulated user
corrects it with up to five clicks inside the error. We measure how much of the error is
fixed, the damage done outside it, and whether the final mask ends worse than it started.
Models: RITM and FocalClick (as released, and with a local-only update rule).

## 1. Requirements

* Python 3.10, PyTorch 2.5 (CUDA optional). Analysis: `pip install -r ../requirements.txt`
* RITM: https://github.com/SamsungLabs/ritm_interactive_segmentation
  checkpoint `coco_lvis_h18_itermask.pth`
* ClickSEG (FocalClick): https://github.com/XavierCHEN34/ClickSEG
  checkpoint HRNet-18s S2, trained on COCO+LVIS
* Datasets: GrabCut, Berkeley and DAVIS, in the versions distributed with RITM.

Copy the files in `scripts/` into the RITM folder (and `run_ritm.py` also into the ClickSEG
folder), so that `isegm` can be imported.

## 2. Pipeline

| Step | Command | Output |
|---|---|---|
| Starting masks | `run_grabcut_v2.bat` / `run_dataset.bat NAME IMG GT` (step 1) | `m0_<dataset>/` |
| RITM runs | same batch files (steps 2–4) | `ritm_<dataset>_main`, `_replay`, `_respect` |
| FocalClick runs | `run_focal_dataset.bat NAME IMG` (native and local-only update) | `focal_<dataset>_*` |
| Statistics, Tables | `python analyze_study.py --manifest manifest.csv --out analysis --davis-images <DAVIS img>` | `cases.csv`, `models.csv`, … |
| Damage split | `python analyze_damage.py --m0 … --main … --ceiling … --out damage_split.csv` | `damage_split.csv` |
| Figs 1, 3, 4, 5 | `python make_figures.py --cases analysis/cases.csv --replay … --out figures` | `figures/` |
| Figs 2, 6, 7 | `python render_cases.py errors …` / `render_cases.py strips …` | `figures/` |

Frozen settings used in the paper: anchor none, zoom-in off, horizontal flip on, at most
5 clicks, stop once 95% of the target error is fixed.

## 3. Data in this folder

* `data/m0_*/cases.csv`, `data/m0_*/images.csv`: every generated case and image check.
* `data/results/`: the `results.csv` of every run used in the paper.
* The 3,879 starting masks (PNG) are attached as a zip to the GitHub release of this paper
  (and archived on Zenodo with it).

## 4. Citation

To be added after publication.
