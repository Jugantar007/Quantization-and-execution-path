"""
quant_04  Calibration sensitivity of full INT8 quantization.

Rebuilds the full-INT8 model with different calibration sets and evaluates
each build on the frozen test set:

    calibration size {50, 200, 500}  x  class balance {balanced, natural}  x  seeds

The paper uses ten seeds (0-9) per configuration: pass `--seeds 0 1 2 3 4 5 6 7 8 9`,
or use the runners in run/. The execution path is taken from QUANT_XNNPACK
(see the README).

Calibration samples come from the training split of the same dataset the model
was trained on (the Kaggle emotion-recognition dataset for the facial model,
RAVDESS training actors for the speech model), never from validation or test
data.

Each completed configuration is appended to
artifacts/results/quant_calibration_partial_<model>.json, so an interrupted
sweep resumes where it stopped. Pass --restart to discard the partial file.

Output: artifacts/results/quant_calibration_sensitivity_<model>.json
        artifacts/figures/quant_calibration_<model>.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # repo/src: config.py, common.py

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config as C
from common import (get_logger, save_json, agreement_metrics, run_tflite,
                    load_keras_compat, keras_saved_model_dir, four_class_summation,
                    labels_8_to_4, USE_XNNPACK)
from quant_01_convert import fer_representative_dataset, ser_representative_dataset
from quant_02_evaluate_formats import load_fer_test, load_ser_test, check_frozen

log = get_logger("quant_04_calib")

CALIBRATION_NOTE = (
    "Calibration samples are drawn from the training split of the dataset the model "
    "was trained on. External datasets (such as FER2013 or ExpW) are not used, since "
    "the model never saw them and they would measure domain shift rather than "
    "calibration sensitivity.")


def build_converter(tag):
    if tag == "fer":
        return tf.lite.TFLiteConverter.from_saved_model(str(C.MODELS / "fer_saved_model"))
    sm = C.MODELS / "ser_saved_model"
    if not sm.exists():
        model, _ = load_keras_compat(C.MODELS / "ser_baseline.keras")
        sm = keras_saved_model_dir(model, "ser")
    return tf.lite.TFLiteConverter.from_saved_model(str(sm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["fer", "ser"], required=True)
    ap.add_argument("--counts", type=int, nargs="+", default=[50, 200, 500])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pertensor", action="store_true")
    ap.add_argument("--float-io", action="store_true")
    ap.add_argument("--restart", action="store_true",
                    help="discard any partial results and sweep from scratch")
    args = ap.parse_args()
    tag = args.model
    int8_io = not args.float_io

    partial_path = C.RESULTS / f"quant_calibration_partial_{tag}.json"
    if args.restart and partial_path.exists():
        partial_path.unlink()

    X, y, class_names = (load_fer_test() if tag == "fer" else load_ser_test())
    check_frozen(tag, len(y))
    rep_fn = fer_representative_dataset if tag == "fer" else ser_representative_dataset

    base_path = C.MODELS / f"{tag}_fp32.tflite"
    if not base_path.exists():
        log.error("run quant_01_convert.py first")
        sys.exit(1)
    base_prob = run_tflite(base_path, X, "fp32 baseline")
    base_acc = float((base_prob.argmax(1) == y).mean())
    log.info("FP32 baseline accuracy: %.2f%%", base_acc * 100)

    y4 = labels_8_to_4(y) if tag == "ser" else None
    base_acc4 = (float((four_class_summation(base_prob).argmax(1) == y4).mean())
                 if tag == "ser" else None)

    # A config is identified by (n, balanced, seed); the settings that change what
    # those mean are recorded so a stale partial file is never silently reused.
    # The execution path is part of the identity: a partial file written on the
    # delegated path must never be resumed into a reference-kernel sweep, or vice versa.
    settings = {"per_channel": not args.pertensor, "int8_io": int8_io,
                "xnnpack": USE_XNNPACK}
    records = []
    if partial_path.exists():
        cached = json.loads(partial_path.read_text())
        if cached.get("settings") == settings:
            records = cached["runs"]
            log.info("resuming: %d config(s) already done in %s",
                     len(records), partial_path.name)
        else:
            log.warning("partial file was written with different settings (%s); "
                        "ignoring it", cached.get("settings"))
    seen = {(r["n_samples"], r["balanced"], r["seed"]) for r in records}

    total = len(args.counts) * 2 * len(args.seeds)
    done = 0
    for n in args.counts:
        for balanced in (True, False):
            for seed in args.seeds:
                done += 1
                if (n, balanced, seed) in seen:
                    log.info("[%d/%d] n=%d bal=%s seed=%d already done, skipping",
                             done, total, n, balanced, seed)
                    continue
                conv = build_converter(tag)
                conv.optimizations = [tf.lite.Optimize.DEFAULT]
                conv.representative_dataset = rep_fn(n=n, balanced=balanced, seed=seed)
                conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                if int8_io:
                    conv.inference_input_type = tf.int8
                    conv.inference_output_type = tf.int8
                if args.pertensor:
                    conv._experimental_disable_per_channel = True
                try:
                    blob = conv.convert()
                except Exception as e:
                    log.error("n=%d balanced=%s seed=%d failed: %s", n, balanced, seed, e)
                    continue

                P = run_tflite(blob, X, f"[{done}/{total}] n={n} bal={balanced} s={seed}")
                acc = float((P.argmax(1) == y).mean())
                ag = agreement_metrics(base_prob, P)
                rec = {"n_samples": n, "balanced": balanced, "seed": seed,
                       "accuracy": acc,
                       "accuracy_delta_points": round((acc - base_acc) * 100, 2), **ag}
                if tag == "ser":
                    rec["accuracy_4class"] = float(
                        (four_class_summation(P).argmax(1) == y4).mean())
                records.append(rec)
                partial_path.write_text(json.dumps(
                    {"model": tag, "settings": settings, "runs": records}, indent=2))
                log.info("n=%3d balanced=%-5s seed=%d | acc %.2f%% (%+.2f pts) | agree %.3f",
                         n, balanced, seed, acc * 100, (acc - base_acc) * 100,
                         ag["top1_agreement"])

    summary = {}
    for n in args.counts:
        for balanced in (True, False):
            sel = [r for r in records if r["n_samples"] == n and r["balanced"] == balanced]
            if not sel:
                continue
            a = np.array([r["accuracy"] for r in sel])
            g = np.array([r["top1_agreement"] for r in sel])
            summary[f"n{n}_{'balanced' if balanced else 'natural'}"] = {
                "accuracy_mean": float(a.mean()), "accuracy_std": float(a.std(ddof=0)),
                "accuracy_min": float(a.min()), "accuracy_max": float(a.max()),
                "accuracy_spread_points": float((a.max() - a.min()) * 100),
                "agreement_mean": float(g.mean()), "agreement_std": float(g.std(ddof=0)),
                "n_runs": len(sel)}

    all_acc = np.array([r["accuracy"] for r in records]) if records else np.array([])
    out = {"model": tag,
           "fp32_baseline_accuracy": base_acc,
           "fp32_baseline_accuracy_4class": base_acc4,
           "counts": args.counts, "seeds": args.seeds,
           "per_channel": not args.pertensor,
           "calibration_source": "TRAINING split only (never val/test)",
           "calibration_note": CALIBRATION_NOTE,
           "runs": records, "summary": summary,
           "overall_spread_points": (float((all_acc.max() - all_acc.min()) * 100)
                                     if all_acc.size else None),
           "interpretation": ("Spread across seeds at fixed n shows how much full-INT8 "
                              "accuracy depends on the calibration draw alone.")}
    save_json(out, C.RESULTS / f"quant_calibration_sensitivity_{tag}.json")
    if partial_path.exists():
        partial_path.unlink()   # only once the real results file is on disk

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for balanced, marker, colour in ((True, "o", "#4d4d4d"), (False, "s", "#999999")):
        xs, ys, es = [], [], []
        for n in args.counts:
            k = f"n{n}_{'balanced' if balanced else 'natural'}"
            if k in summary:
                xs.append(n)
                ys.append(summary[k]["accuracy_mean"] * 100)
                es.append(summary[k]["accuracy_std"] * 100)
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker=marker, capsize=4, color=colour,
                        label="balanced" if balanced else "natural")
    ax.axhline(base_acc * 100, ls="--", color="black", lw=1, label="FP32 baseline")
    ax.set_xlabel("calibration samples")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"{tag.upper()} full-INT8 calibration sensitivity "
                 f"(mean $\\pm$ SD over {len(args.seeds)} seeds)", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(C.FIGURES / f"quant_calibration_{tag}.png", dpi=300)
    plt.close(fig)
    log.info("saved -> %s", C.RESULTS / f"quant_calibration_sensitivity_{tag}.json")


if __name__ == "__main__":
    main()
