# Running the workstation experiments

All scripts in `scripts/quant/` and `scripts/analysis/` run on an x86 workstation
(Windows 11, Python 3.10, RTX 4060 in this study). Set up the environment and dataset
paths as described in the README first.

## Inputs

The corrected training notebooks in `training/` produced the baseline models and frozen
test sets. Nothing here retrains them.

| File | Used for |
|---|---|
| `outputs/FER/jugantarFER_corrected.pth` | facial model weights, ONNX re-export |
| `outputs/FER/jugantarFER_corrected.onnx` | facial conversion chain |
| `outputs/FER/fer_split.json` | the frozen facial test split (1948 images) |
| `outputs/SER/jugantarSER_corrected.keras` | speech model weights |
| `outputs/SER/ser_test_set.npz` | the frozen speech test set (240 samples) |

## Run order

```
quant_00_prepare.py                     stage and verify inputs            (~7 min)
quant_01_convert.py                     build the five formats per model   (~9 min)
quant_02_evaluate_formats.py            evaluate, reference kernels
quant_08_xnnpack_formats.py             evaluate, XNNPACK delegate
quant_03_layerwise_debug.py --model fer --top 15     per-layer error
quant_05_selective_quant.py --model fer --ks 3 5 10 15   mixed precision
quant_04_calibration_sensitivity.py --model {fer,ser} --seeds 0 1 2 3 4 5 6 7 8 9
quant_06_qat_ser.py                     QAT, speech model
quant_09_qat_control_ser.py             fine-tuning control for QAT
quant_10_finetune_ptq_fer.py            fine-tune-then-PTQ, facial model
quant_11_finetune_decomposition_fer.py  split the fine-tuning gain by path
quant_12_delegate_prepare_diag.py       XNNPACK prepare failure diagnosis
quant_13_stage_fer_test.py build|verify facial test set for the Pi
quant_07_stage_mcnemar_input.py         stage predictions for the McNemar tests
```

quant_03 must run before quant_05. quant_04 and quant_06 are independent of the rest.
For the 10-seed calibration sweeps, use `run/run_10seeds_xnnpack.ps1` and
`run/run_10seeds_reference.ps1` (see the comments at the top of each).

## Execution path

`QUANT_XNNPACK=1` makes every script use the XNNPACK delegate; otherwise the reference
kernels are used. With `ai-edge-litert` 2.1.6 the delegate is applied regardless, so the
reference path needs 2.1.4 (see the README).

## Run time

Quantized EfficientNet-B0 graphs are slow on the x86 reference kernels: about 2.2 s per
image for dynamic range and INT8, so one facial format over the full test set takes about
70 minutes. Two things help:

- quant_02 caches per-format predictions in `artifacts/cache/preds_*.npy`, keyed by the
  model file's modification time and size, so re-runs take seconds.
- Formats can run in parallel processes and be merged by a final run:

```bash
for f in dynrange int8_full_perchannel int8_full_pertensor; do
  QUANT_NUM_THREADS=9 python scripts/quant/quant_02_evaluate_formats.py --models fer --formats $f &
done; wait
python scripts/quant/quant_02_evaluate_formats.py      # merges from the cache and writes the JSON
```

`QUANT_NUM_THREADS` sets the interpreter thread count (default `min(8, cpu_count)`).

## Statistics

```bash
python scripts/quant/quant_07_stage_mcnemar_input.py
python scripts/analysis/mcnemar_compare.py --preds-dir artifacts/mcnemar_input/deployed4 --model both
python scripts/analysis/calib_stats.py outputs/quant/calib10/calib10_fer_xnnpack.json outputs/quant/calib10/calib10_ser_xnnpack.json
python scripts/analysis/latency_bb.py outputs/pi
```

Every script writes into `artifacts/`. Results cited in the paper were copied into
`outputs/` (see `docs/paper_map.md`).
