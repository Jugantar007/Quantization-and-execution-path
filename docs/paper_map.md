# Which file backs which part of the paper

Section numbers follow the 1 Dec 2026 manuscript. "XNNPACK" files are the accelerated
execution path that the headline accuracies use; files without the suffix are reference kernels.

| Paper section / item | File(s) in `outputs/` | Produced by |
|---|---|---|
| 5.1 Corrected baselines | `FER/fer_corrected_results.json`, `SER/ser_corrected_results.json` | `training/*.ipynb` |
| 5.2 Accuracy across formats | `quant/quant_format_evaluation_xnnpack.json` (and `quant_format_evaluation.json`) | `quant_02`, `quant_08` |
| 5.2 McNemar table, paired CIs, TOST, gained/lost counts | `quant/mcnemar_{fer,ser,ser8}_xnnpack.json`, `quant/tables/mcnemar*_xnnpack.md` | `quant_07`, `analysis/mcnemar_compare.py`, `analysis/review_stats.py` |
| 5.3 Execution path | `quant/quant_format_evaluation*.json`, `quant/quant_delegate_prepare_diag.json` | `quant_02`, `quant_08`, `quant_12` |
| 5.4 Error attribution, selective INT8 | `quant/quant_layerwise_{fer,ser}.{json,csv}`, `quant/quant_selective_*_xnnpack.json`, `quant/figures/quant_layerwise_*.png` | `quant_03`, `quant_05` |
| 5.5 Calibration sensitivity, Tab. 7, Fig. 5 | `quant/calib10/calib10_{fer,ser}_{xnnpack,reference}.json` (10 seeds per configuration on each path); `quant/quant_calibration_sensitivity_{fer,ser}*.json` (earlier 3-seed sweeps, reproduced exactly by seeds 0-2) | `quant_04` via `run/*.ps1`; `analysis/calib_stats.py`, `analysis/fig5_calibration.py` |
| 5.6 Quantization-aware training | `quant/quant_qat_ser.json`, `quant/quant_qat_control_ser.json`, `quant/quant_finetune_*_fer.json` | `quant_06`, `quant_09`, `quant_10`, `quant_11` |
| 5.7 On-device latency, Tab. 9 (speed-up, 4 threads) | `pi/pi_01_sweep.json` | `pi_01_benchmark.py sweep`; intervals by `analysis/latency_bb.py` |
| 5.7 Thread sweep, Tab. 10 (x86 vs Pi) | `pi/pi_01_threads.json`, `pi/pi_01_threads_r022_x86.json`, `pi/pi_01_compare_r023.json` | `pi_01_benchmark.py threads`, `pi_01_compare.py` |
| 5.8 Memory | `pi/pi_02_memory_r028.json` (r026 is the earlier run) | `pi_02_memory.py` |
| 5.7/5.8 Throughput | `pi/pi_03_throughput_r032.json` | `pi_03_throughput.py` |
| 5.9 Thermal behaviour | `pi/pi_04_thermal_r033.json` | `pi_04_thermal.py` |
| 5.10 Cross-platform reproducibility | `pi/pi_05_parity_r042.json` (Pi), `pi/pi_05_parity_r901_x86.json` (x86), `pi/pi_06_dynrange_diag_r04*.json` | `pi_05_parity.py`, `pi_06_dynrange_parity_diag.py` |
| 5.12 Limitations: provenance counts | `pi/pi_audit_envelopes_r038.json` | `pi_audit_envelopes.py` |
| Runtime check on the Pi | `pi/pi_00_verify.json`, `pi/pi_01_baseline.json` | `pi_00_verify.py` |

