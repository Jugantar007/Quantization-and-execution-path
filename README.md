# Execution path and calibration dependence in post-training quantization of emotion-recognition models
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24979674.svg)](https://doi.org/10.5281/zenodo.24979674)

Code, result files and figures for the paper *"Execution Path and Calibration Dependence in
Post-Training Quantization of Deep Emotion Recognition Models for Edge Deployment"*.

The study quantizes two emotion-recognition models, a facial model (EfficientNet-B0, 4 classes)
and a speech model (CNN on mel spectrograms, 8 classes folded to 4), into FP16, dynamic-range
and full-INT8 TFLite builds. It then measures:

- accuracy of every format on the full test sets, on two execution paths (reference kernels and the XNNPACK delegate);
- per-layer error attribution and selective (mixed-precision) quantization;
- calibration sensitivity: 3 sizes x 2 class distributions x 10 random seeds, on both paths;
- quantization-aware training for the speech model;
- on-device latency, memory, throughput and thermal behaviour on a Raspberry Pi 4, plus x86/Pi output parity.

## Repository layout

```
src/                 config.py (paths, class orders, frozen test sizes), common.py (metrics, TFLite runner)
scripts/quant/       quant_00 ... quant_13   workstation pipeline: convert, evaluate, layerwise, calibration, QAT ...
scripts/pi/          pi_00 ... pi_06         Raspberry Pi measurements (pi_common.py is shared by these)
scripts/analysis/    McNemar + bootstrap CIs + TOST, latency block bootstrap, calibration stats, Fig. 5
run/                 PowerShell runners for the 10-seed calibration sweeps
training/            the two training notebooks that produced the baseline models
outputs/             result files the paper cites (tracked in git)
  FER/, SER/           baseline checkpoints, split manifest, test-set results
  quant/               format evaluation, McNemar, layerwise, selective, QAT, calibration; tflite builds used on the Pi
  quant/calib10/       10-seed calibration sweeps on both execution paths (Tab. 7, Fig. 5)
  quant/figures/, quant/tables/
  pi/                  on-device runs (latency, threads, memory, throughput, thermal, parity)
docs/                workstation.md, raspberry_pi.md, paper_map.md (which file backs each result)
requirements/        workstation.txt (Windows/x86), pi.txt (Raspberry Pi)
```

Not tracked (see `.gitignore`): `emotion_data/` (raw images), `artifacts/` (everything the scripts
regenerate: TFLite builds, caches, partial results, logs), virtual environments, `paths.local.json`.

## Setup (workstation)

Python 3.10 on Windows 11 with an RTX 4060 was used for all workstation results.

```powershell
python -m venv .venv-qat
.\.venv-qat\Scripts\pip install -r requirements\workstation.txt
copy paths.local.example.json paths.local.json     # dataset paths, see below
```

## Datasets

The raw datasets are not included in this repository. Download them from the original sources:

| Model | Dataset | Source | Used for |
|---|---|---|---|
| Facial (FER) | Emotion Recognition Dataset (4 classes: angry, happy, neutral, sad) | [Kaggle: sujaykapadnis/emotion-recognition-dataset](https://www.kaggle.com/datasets/sujaykapadnis/emotion-recognition-dataset) | training, calibration, 1,948-image test set |
| Speech (SER) | RAVDESS, speech audio only (24 actors, 8 emotions) | [Zenodo 10.5281/zenodo.1188976](https://doi.org/10.5281/zenodo.1188976) or [Kaggle mirror](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio) | training, calibration, 240-clip test set |

**Where to put them**

1. Create a folder `emotion_data/` in the repository and unzip the Kaggle archive into it.
   The archive contains a `dataset/` folder with the four class folders, giving
   `emotion_data/dataset/Angry/...`. The paths in `outputs/FER/fer_split.json` are relative
   to the repository root, so the train/test split is reproduced exactly.
2. Put RAVDESS anywhere you like.
3. In `paths.local.json`, set `ravdess_root` to the RAVDESS folder. `fer_data_root` defaults to
   `emotion_data/dataset` and only needs setting if the images are elsewhere.

**What is already included**

- `outputs/FER/fer_split.json`: the exact train/validation/test file lists for the facial model.
- `outputs/SER/ser_test_set.npz`: the frozen 240-clip speech test set (mel spectrograms as
  224 x 224 images), so the speech results can be reproduced without downloading RAVDESS.
  It is derived from RAVDESS and shared under the same CC BY-NC-SA 4.0 licence.
- The facial test set as a single file (`outputs/FER/fer_test_set.npz`, 219 MB compressed)
  is too large for GitHub. Rebuild it with `scripts/quant/quant_13_stage_fer_test.py build`
  once the images are in place.

**Citation for RAVDESS:** S. R. Livingstone and F. A. Russo, "The Ryerson Audio-Visual Database of
Emotional Speech and Song (RAVDESS)," *PLoS ONE*, vol. 13, no. 5, e0196391, 2018.

Then stage the inputs once:

```powershell
.\.venv-qat\Scripts\python scripts\quant\quant_00_prepare.py
.\.venv-qat\Scripts\python scripts\quant\quant_13_stage_fer_test.py build
```

## Choosing the execution path

| Path | How to get it |
|---|---|
| XNNPACK delegate | `ai-edge-litert` 2.1.6 (delegates by default), or set `QUANT_XNNPACK=1` |
| Reference kernels | `ai-edge-litert` **2.1.4** with `QUANT_XNNPACK=0`. On 2.1.6, `QUANT_XNNPACK=0` still runs delegated |

The reference-path runner (`run/run_10seeds_reference.ps1`) checks the litert version and refuses to start on the wrong one.

## Reproducing the main results

| Paper item | Command |
|---|---|
| Format accuracy, both paths | `scripts/quant/quant_01_convert.py`, then `quant_02_evaluate_formats.py` (reference) and `quant_08_xnnpack_formats.py` (XNNPACK) |
| McNemar, paired CIs, TOST | `quant_07_stage_mcnemar_input.py`, then `scripts/analysis/mcnemar_compare.py` and `review_stats.py accuracy ...` |
| Layerwise error, selective INT8 | `quant_03_layerwise_debug.py`, `quant_05_selective_quant.py` |
| Calibration sweep (Tab. 7, Fig. 5) | `run\run_10seeds_xnnpack.ps1`, `run\run_10seeds_reference.ps1`, then `scripts/analysis/calib_stats.py` and `fig5_calibration.py` |
| QAT (speech) | `quant_06_qat_ser.py`, `quant_09_qat_control_ser.py` |
| Pi latency / memory / thermal / parity | `scripts/pi/pi_0*.py` on the Pi (see `docs/raspberry_pi.md`); intervals with `scripts/analysis/latency_bb.py outputs/pi` |

Full run order and run-time notes: `docs/workstation.md`. Every script writes into `artifacts/`;
results cited in the paper were copied into `outputs/`.

## Raspberry Pi

Raspberry Pi 4 Model B (2 GB RAM, Rev 1.5), Debian 13, Python 3.13, `ai-edge-litert==2.1.4`.
Setup and run order: `docs/raspberry_pi.md`.

## Notes

- Each model was trained once; training-seed variance is not measured. The 10-seed calibration
  sweep varies only the calibration sample.
- An earlier version of the training pipeline over-reported accuracy because of evaluation
  leakage; the notebooks in `training/` describe each fix.
- The git commit hashes recorded inside the result files refer to the original working
  repository, not to this one.
## Citation

If you use this code or these results, please cite:

J. Sensua, "Execution Path and Calibration Dependence in Post-Training Quantization of Deep Emotion Recognition Models for Edge Deployment: code and results," v1.0.0, Zenodo, 2026. doi: [10.5281/zenodo.24979674](https://doi.org/10.5281/zenodo.24979674)
