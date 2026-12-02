#!/usr/bin/env python3
"""
pi_05  Accuracy parity: does the Raspberry Pi reproduce the workstation's predictions?

Runs every build on the frozen test sets on the Pi and compares, per build, the
number of correct predictions with the workstation result, and, per pair of
builds, the McNemar disagreement counts. It does not change the frozen splits.

Baseline choice
  The Pi's default interpreter path is delegated, so the comparison uses the
  workstation's XNNPACK results (quant_format_evaluation_xnnpack.json and the
  *_xnnpack McNemar files). The speech test set is 8-class (240 samples), so the
  8-class McNemar file is the speech baseline; the 4-class numbers describe a
  different task.

Test sets
  outputs/SER/ser_test_set.npz and outputs/FER/fer_test_set.npz (built by
  quant_13). Families whose test set is missing are listed in `skipped`.

Preprocessing and the inference loop follow src/common.py:run_tflite and
quant_02's loaders exactly, so any difference comes from the platform, not the
harness.

Output: artifacts/results/pi_05_parity_r<NNN>.json (+ timestamped archive)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pi_common as P

LITERT_PIN = "2.1.4"

SER_TEST = P.ROOT / "outputs" / "SER" / "ser_test_set.npz"
FER_TEST = P.ROOT / "outputs" / "FER" / "fer_test_set.npz"
FER_SPLIT = P.ROOT / "outputs" / "FER" / "fer_split.json"
QUANT = P.ROOT / "outputs" / "quant"

# config.py is not importable here (it pulls in the workstation packages); these are its
# IMAGENET_MEAN/IMAGENET_STD verbatim. quant_13 records the same constants next
# to the npz it wrote, so a mismatch is checkable rather than latent.
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)

# model stem -> the format key the workstation result files use
SER_BUILDS = {
    "ser_fp32": "fp32",
    "ser_fp16": "fp16",
    "ser_dynrange": "dynrange",
    "ser_int8_full_perchannel": "int8_full_perchannel",
    "ser_int8_full_pertensor": "int8_full_pertensor",
    "ser_qat_int8": "qat_int8",
    "ser_ptq_finetuned_int8": "ptq_finetuned_int8",
    # selective builds -- see the note on FER_BUILDS.
    "ser_int8_selective_k3": "int8_selective_k3",
    "ser_int8_selective_k5": "int8_selective_k5",
    "ser_int8_selective_k10": "int8_selective_k10",
    "ser_int8_selective_k15": "int8_selective_k15",
}

FER_BUILDS = {
    "fer_fp32": "fp32",
    "fer_fp16": "fp16",
    "fer_dynrange": "dynrange",
    "fer_int8_full_perchannel": "int8_full_perchannel",
    "fer_int8_full_pertensor": "int8_full_pertensor",
    # The selective and fine-tuned builds are included so that all 21 builds
    # get an accuracy check on the board, not only the original formats.
    "fer_int8_selective_k3": "int8_selective_k3",
    "fer_int8_selective_k5": "int8_selective_k5",
    "fer_int8_selective_k10": "int8_selective_k10",
    "fer_int8_selective_k15": "int8_selective_k15",
    "fer_finetuned_int8": "finetuned_int8",
}

# Baselines for the builds above that `quant_format_evaluation*.json` does not
# carry. The selective sweep and the fine-tune decomposition wrote their own
# files, and both record both execution paths. `_extra_baselines` picks the
# column matching the run's mode rather than whichever is first.
SELECTIVE_FILE = "quant_selective_{fam}{suffix}.json"
FINETUNE_FILE = "quant_finetune_decomposition_fer.json"
FINETUNE_PATH_KEY = {"delegated": "XNNPACK", "reference": "reference kernels"}


def _prep_ser(x_u8: np.ndarray) -> np.ndarray:
    """quant_02:load_ser_test -- /255 and nothing else."""
    return x_u8.astype(np.float32) / 255.0


def _prep_fer(x_u8: np.ndarray) -> np.ndarray:
    """quant_02:load_fer_test -- /255 then ImageNet mean/std."""
    return (x_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD


# family -> everything that differs between the two. Adding a family means
# adding a row here, not a branch in main().
FAMILIES = {
    "ser": {"test": SER_TEST, "builds": SER_BUILDS, "n_classes": 8,
            "prep": _prep_ser, "mcnemar": "mcnemar_ser8",
            "prep_note": "X.astype(float32)/255.0 (quant_02:load_ser_test)"},
    "fer": {"test": FER_TEST, "builds": FER_BUILDS, "n_classes": 4,
            "prep": _prep_fer, "mcnemar": "mcnemar_fer",
            "prep_note": ("(X.astype(float32)/255.0 - IMAGENET_MEAN)/IMAGENET_STD "
                          "(quant_02:load_fer_test)")},
}


# ------------------------------------------------------------------- metrics
def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def metrics_from_cm(cm: np.ndarray) -> dict:
    """sklearn is not installed on the Pi and is not being added for five scalars.

    Definitions are the standard ones sklearn implements: balanced accuracy is
    the mean of per-class recall over classes with support; macro F1 averages
    over all `k` classes; weighted F1 weights by support. Where a definitional
    choice exists it is stated, because a metric that differs by convention
    would otherwise read as a parity failure. The confusion matrix is reported
    alongside so any figure here can be recomputed under another convention.
    """
    n = int(cm.sum())
    support = cm.sum(1)
    pred_n = cm.sum(0)
    tp = np.diag(cm)

    acc = float(tp.sum() / n) if n else float("nan")

    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
        precision = np.where(pred_n > 0, tp / np.maximum(pred_n, 1), 0.0)
    rec_f = np.nan_to_num(recall, nan=0.0)
    denom = precision + rec_f
    f1 = np.where(denom > 0, 2 * precision * rec_f / np.maximum(denom, 1e-12), 0.0)

    present = support > 0
    bal_acc = float(np.mean(recall[present])) if present.any() else float("nan")
    macro_f1 = float(np.mean(f1))
    weighted_f1 = float(np.sum(f1 * support) / n) if n else float("nan")

    pe = float(np.sum(support * pred_n) / (n * n)) if n else float("nan")
    kappa = float((acc - pe) / (1 - pe)) if (1 - pe) else float("nan")

    return {
        "n_samples": n,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohen_kappa": kappa,
        "per_class_recall": [None if not p else float(r)
                             for r, p in zip(recall, present)],
        "confusion_matrix": cm.tolist(),
        "metric_conventions": {
            "balanced_accuracy": "mean per-class recall over classes with support",
            "macro_f1": f"unweighted mean of F1 over all {cm.shape[0]} classes",
            "weighted_f1": "support-weighted mean of F1",
            "cohen_kappa": "(po - pe) / (1 - pe), pe from marginal products",
        },
    }


# ----------------------------------------------------------------- inference
def predict(model_path: Path, Xu8: np.ndarray, prep, mode: str,
            threads: int) -> dict:
    """Faithful port of common.run_tflite -- see module docstring.

    `Xu8` is the raw uint8 test set and `prep` is the family's normalisation,
    applied one sample at a time. See the module docstring on why this is not
    hoisted out of the loop: on FER the hoisted array is 1.17 GB.
    """
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    kw = {"model_path": str(model_path), "num_threads": threads}
    if mode == "reference":
        kw["experimental_op_resolver_type"] = \
            OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    elif mode == "requested":
        kw["experimental_default_delegate_latest_features"] = True

    out = {"model": model_path.name, "mode": mode, "threads": threads,
           "ok": False, "error": None}

    with P.capture_stderr() as box:
        try:
            interp = Interpreter(**kw)
            interp.allocate_tensors()
            det = interp._get_ops_details()
            parts = [d for d in det if d["op_name"] == "DELEGATE"]
            inp = interp.get_input_details()[0]
            od = interp.get_output_details()[0]

            n = len(Xu8)
            probs = np.empty((n, int(od["shape"][-1])), dtype=np.float64)
            for i in range(n):
                x = prep(Xu8[i:i + 1])
                if inp["dtype"] in (np.int8, np.uint8):
                    scale, zp = inp["quantization"]
                    lo, hi = (-128, 127) if inp["dtype"] == np.int8 else (0, 255)
                    x = (np.clip(np.round(x / scale + zp), lo, hi).astype(inp["dtype"])
                         if scale else x.astype(inp["dtype"]))
                else:
                    x = x.astype(inp["dtype"])
                interp.set_tensor(inp["index"], x)
                interp.invoke()
                y = interp.get_tensor(od["index"])
                if od["dtype"] in (np.int8, np.uint8):
                    scale, zp = od["quantization"]
                    y = (y.astype(np.float32) - zp) * scale
                probs[i] = y[0].astype(np.float64)

            softmaxed = False
            if not np.allclose(probs.sum(1), 1.0, atol=1e-2):
                e = np.exp(probs - probs.max(1, keepdims=True))
                probs = e / e.sum(1, keepdims=True)
                softmaxed = True

            out.update({
                "ok": True,
                "delegate_partitions": len(parts),
                "plan_nodes": len(det),
                "input_dtype": np.dtype(inp["dtype"]).name,
                "output_dtype": np.dtype(od["dtype"]).name,
                "softmax_applied": softmaxed,
                "predictions": probs.argmax(1).astype(int).tolist(),
            })
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    err = box["text"]
    out["xnnpack_line_present"] = P.XNNPACK_LINE in err
    out["stderr"] = err.strip()[:1500]
    return out


# ----------------------------------------------------------------- baselines
def _extra_baselines(family: str, path_kind: str, suffix: str) -> dict:
    """Accuracies for the nine builds `quant_format_evaluation*.json` omits.

    The selective sweep and the fine-tune decomposition each wrote their own
    result file, so the four selective-k builds per family and
    `fer_finetuned_int8` are loaded from there.

    Both source files record both execution paths, and the two differ a lot
    here -- `fer_finetuned_int8` is 0.6632 on reference kernels and 0.6725
    delegated, and the selective FER builds move ~9 points between paths. So
    the path is selected explicitly from the run's mode rather than taken from
    whichever key happens to come first.

    There are no committed McNemar comparisons for any of these builds, so they
    are checked at correct-count granularity only; `mcnemar_pair_check` still
    covers the original five per family and nothing here changes it.
    """
    out = {}
    sel = QUANT / SELECTIVE_FILE.format(fam=family, suffix=suffix)
    if sel.exists():
        try:
            runs = json.loads(sel.read_text()).get("selective_runs", [])
        except Exception:
            runs = []
        for r in runs:
            k = r.get("k_layers_kept_float")
            a = r.get("accuracy")
            if k is not None and a is not None:
                out[f"int8_selective_k{int(k)}"] = {
                    "accuracy": a, "source": sel.name,
                    "k_layers_kept_float": int(k)}

    if family == "fer":
        ft = QUANT / FINETUNE_FILE
        if ft.exists():
            try:
                paths = json.loads(ft.read_text()).get("paths", {})
                key = FINETUNE_PATH_KEY[path_kind]
                a = paths.get(key, {}).get("ptq_finetuned_accuracy")
            except Exception:
                a = None
            if a is not None:
                out["finetuned_int8"] = {
                    "accuracy": a, "source": f"{ft.name}:paths.{key}"}
    return out


def load_baselines(family: str, path_kind: str) -> dict:
    """Workstation accuracies for one family, on the matching execution path.

    The Pi's default path is delegated, so the delegated baselines are used.
    For the facial model the two paths differ by 10.6 accuracy points on
    `int8_full_perchannel` (61.24 reference against 71.82 delegated), so the
    wrong baseline would make the board look broken.
    """
    suffix = "_xnnpack" if path_kind == "delegated" else ""
    mcname = FAMILIES[family]["mcnemar"]
    fe = json.loads((QUANT / f"quant_format_evaluation{suffix}.json").read_text())
    mc = json.loads((QUANT / f"{mcname}{suffix}.json").read_text())

    acc = {}
    for fmt, v in fe.get(family, {}).items():
        if isinstance(v, dict) and "accuracy" in v:
            acc[fmt] = {"accuracy": v["accuracy"], "source": f"quant_format_evaluation{suffix}.json"}
    for fmt, a in (mc.get("accuracy_by_format") or {}).items():
        val = a / 100.0
        if fmt in acc:
            # Cross-check: the two files must agree where they overlap.
            if abs(acc[fmt]["accuracy"] - val) > 5e-4:
                acc[fmt]["disagreement_with_mcnemar"] = val
        else:
            acc[fmt] = {"accuracy": val, "source": f"{mcname}{suffix}.json"}

    acc.update(_extra_baselines(family, path_kind, suffix))
    return {
        "family": family,
        "path_kind": path_kind,
        "files": [f"quant_format_evaluation{suffix}.json", f"{mcname}{suffix}.json"],
        "accuracy_by_format": acc,
        "mcnemar_comparisons": mc.get("comparisons", []),
    }


def discordance(pred_a: list, pred_b: list, y: np.ndarray) -> dict:
    """McNemar's b/c between two formats -- a joint test the marginals cannot make.

    Two formats can share an accuracy and still disagree on which samples they
    get right. The workstation recorded b and c per pair; reproducing them is a far
    stronger parity claim than reproducing an accuracy, because it constrains
    the per-sample predictions and not just their sum.
    """
    a = np.asarray(pred_a) == y
    b_ = np.asarray(pred_b) == y
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    return {"b": b, "c": c, "n_discordant": b + c,
            "agreement": float(np.mean(np.asarray(pred_a) == np.asarray(pred_b)))}


def check_runtime() -> str:
    ver = P.litert_version()
    if ver is None:
        sys.exit(f"ai_edge_litert is not importable under {sys.executable}.")
    if ver != LITERT_PIN:
        sys.exit(f"litert {ver} but the measurements are pinned to {LITERT_PIN}. Refusing.")
    return ver


def run_family(fam: str, spec: dict, models: dict, path_kind: str,
               args) -> dict:
    """One family end to end: load, predict every build, compare, pair-check."""
    d = np.load(spec["test"])
    Xu8, y = d["X"], d["y"].astype(np.int64)
    if Xu8.dtype != np.uint8:
        sys.exit(f"{fam}: test set X is {Xu8.dtype}, expected uint8. Both "
                 f"committed test sets store raw uint8 and normalise at load; "
                 f"a float32 file would also not fit in RAM here.")
    n = len(y)
    n_classes = spec["n_classes"]
    base = load_baselines(fam, path_kind)
    print(f"\n{fam.upper()}: n={n}, {n_classes} classes, "
          f"X {Xu8.dtype} {Xu8.nbytes/1e6:.0f} MB")
    print(f"  baseline {path_kind}: {', '.join(base['files'])}")

    builds = spec["builds"]
    integrity = P.verify_models([models[s] for s in builds if s in models])

    results = {}
    for stem, fmt in builds.items():
        if stem not in models:
            print(f"  {stem:32s} MODEL ABSENT")
            continue
        r = predict(models[stem], Xu8, spec["prep"], args.mode, args.threads)
        if not r["ok"]:
            print(f"  {stem:32s} FAILED: {str(r['error'])[:60]}")
            results[fmt] = r
            continue
        cm = confusion(y, np.asarray(r["predictions"]), n_classes)
        r["metrics"] = metrics_from_cm(cm)
        r["confusion_matrix"] = cm.tolist()

        b = base["accuracy_by_format"].get(fmt)
        if b:
            # Compare CORRECT COUNTS, not floats. The mcnemar_*.json files
            # store accuracy as a percentage rounded to 3 dp, so an exactly
            # reproduced count reads as a ~1e-6 disagreement against a float.
            # Accuracy on a frozen test set is a count over n; that is the
            # granularity to compare at, and it
            # cannot be fooled by the baseline's stored precision.
            mine_correct = int(round(r["metrics"]["accuracy"] * n))
            base_correct = int(round(b["accuracy"] * n))
            r["baseline"] = {
                **b,
                "delta_accuracy": r["metrics"]["accuracy"] - b["accuracy"],
                "n_correct_pi": mine_correct,
                "n_correct_group_a": base_correct,
                "delta_samples": mine_correct - base_correct,
                "exact_match": mine_correct == base_correct,
                "comparison_granularity": f"correct counts out of {n}",
            }
            tag = ("EXACT" if r["baseline"]["exact_match"]
                   else f"{r['baseline']['delta_samples']:+d} sample(s)")
            print(f"  {stem:32s} {mine_correct:>5d}/{n} vs {base_correct:<5d} "
                  f"{tag:>14s}  parts={r['delegate_partitions']}")
        else:
            r["baseline"] = None
            print(f"  {stem:32s} acc={r['metrics']['accuracy']:.6f}  no baseline")
        results[fmt] = r

    # ---- pairwise discordance against the workstation McNemar table
    pair_check = []
    got = {f: r for f, r in results.items() if r.get("ok")}
    for comp in base["mcnemar_comparisons"]:
        fa, fb = comp.get("format_a"), comp.get("format_b")
        if fa in got and fb in got:
            mine = discordance(got[fa]["predictions"], got[fb]["predictions"], y)
            pair_check.append({
                "format_a": fa, "format_b": fb,
                "pi": mine,
                "group_a": {"b": comp.get("b"), "c": comp.get("c"),
                            "n_discordant": comp.get("n_discordant"),
                            "agreement": comp.get("agreement")},
                "b_match": mine["b"] == comp.get("b"),
                "c_match": mine["c"] == comp.get("c"),
            })
    n_pair_exact = sum(1 for p in pair_check if p["b_match"] and p["c_match"])
    print(f"  McNemar b/c pairs reproduced exactly: "
          f"{n_pair_exact}/{len(pair_check)}")

    exact = [f for f, r in results.items()
             if r.get("baseline") and r["baseline"]["exact_match"]]
    compared = [f for f, r in results.items() if r.get("baseline")]
    # A build that would not construct must not shrink the denominator.
    # A build that fails to prepare must not simply drop out of the
    # comparison and leave `full_parity: true`. Failures are named in the
    # summary and `full_parity` is False whenever one occurred.
    failed = [f for f, r in results.items() if not r.get("ok")]
    if failed:
        print(f"  {len(failed)} build(s) FAILED TO RUN: {', '.join(failed)}")
    return {
        "family": fam,
        "n_test": n,
        "n_classes": n_classes,
        "test_set": str(spec["test"].relative_to(P.ROOT)),
        "preprocessing": spec["prep_note"],
        "baseline": {k: v for k, v in base.items() if k != "mcnemar_comparisons"},
        "model_integrity": integrity,
        "results": results,
        "mcnemar_pair_check": pair_check,
        "summary": {
            "builds_attempted": len(builds),
            "builds_compared": len(compared),
            "builds_exact": len(exact),
            "builds_failed": len(failed),
            "failed_formats": failed,
            "exact_formats": exact,
            "mcnemar_pairs_checked": len(pair_check),
            "mcnemar_pairs_exact": n_pair_exact,
            "full_parity": (len(compared) > 0
                            and not failed
                            and len(exact) == len(compared)
                            and n_pair_exact == len(pair_check)),
            "full_parity_note": (
                "False if any build failed to construct, even when every build "
                "that ran matched. A build that will not run on the target is a "
                "deployment fact, not an absence of evidence."),
        },
    }


def main(args) -> int:
    P.reserve_result(args.name, args.run)
    prov = P.provenance_gate()
    litert = check_runtime()
    t_start = time.perf_counter()

    path_kind = "delegated" if args.mode in ("default", "requested") else "reference"
    models = {m.stem: m for m in P.find_models()}
    want = [f.strip().lower() for f in args.families.split(",") if f.strip()]
    for f in want:
        if f not in FAMILIES:
            sys.exit(f"unknown family {f!r}; have {sorted(FAMILIES)}")

    print(f"litert {litert}, mode={args.mode}, threads={args.threads}, "
          f"families={','.join(want)}")

    families, skipped = {}, []
    for fam in want:
        spec = FAMILIES[fam]
        if not spec["test"].exists():
            skipped.append({
                "family": fam.upper(),
                "reason": f"{spec['test'].name} is not present in this checkout",
                "test_set": str(spec["test"].relative_to(P.ROOT)),
                "what_would_unblock_it": (
                    "build it with scripts/quant/quant_13_stage_fer_test.py on the "
                    "workstation -- it verifies against the workstation correct counts "
                    "before the file is transferred" if fam == "fer" else
                    "the committed test set is missing from the checkout"),
            })
            print(f"\n{fam.upper()}: SKIPPED -- {spec['test'].name} absent")
            continue
        families[fam] = run_family(fam, spec, models, path_kind, args)

    agg = {
        "families_run": sorted(families),
        "families_skipped": [s["family"] for s in skipped],
        "builds_compared": sum(f["summary"]["builds_compared"] for f in families.values()),
        "builds_exact": sum(f["summary"]["builds_exact"] for f in families.values()),
        "builds_failed": sum(f["summary"].get("builds_failed", 0) for f in families.values()),
        "failed_formats": {k: v["summary"].get("failed_formats", [])
                           for k, v in families.items()
                           if v["summary"].get("failed_formats")},
        "mcnemar_pairs_checked": sum(f["summary"]["mcnemar_pairs_checked"] for f in families.values()),
        "mcnemar_pairs_exact": sum(f["summary"]["mcnemar_pairs_exact"] for f in families.values()),
        "full_parity_by_family": {k: v["summary"]["full_parity"] for k, v in families.items()},
        "full_parity": bool(families) and all(
            v["summary"]["full_parity"] for v in families.values()),
    }

    payload = {
        "item": "parity",
        "script": "scripts/pi/pi_05_parity.py",
        "run": args.run,
        "reports_timing": False,
        "note": ("Accuracy parity, aarch64 vs the workstation's x86 numbers, on the "
                 "committed frozen test sets. Does not re-derive accuracy and "
                 "does not touch the frozen splits. Results are nested under "
                 "`families`."),
        "parameters": {"mode": args.mode, "threads": args.threads,
                       "families_requested": want,
                       "normalisation": "per-sample inside the inference loop"},
        "environment_start": ENV_START,
        "provenance": prov,
        "governor_observed": P.governor(),
        "clock_policy": "recorded:not-gated (no timing reported)",
        "families": families,
        "skipped": skipped,
        "summary": agg,
        "wall_seconds_operational": round(time.perf_counter() - t_start, 2),
    }
    payload["environment_end"] = P.environment()
    payload["void"] = False

    path = P.save_result(args.name, payload, args.run)
    s = payload["summary"]
    print(f"\n  parity: {s['builds_exact']}/{s['builds_compared']} builds exact, "
          f"{s['mcnemar_pairs_exact']}/{s['mcnemar_pairs_checked']} McNemar pairs exact, "
          f"full_parity={s['full_parity']}")
    for fam, ok in s["full_parity_by_family"].items():
        f = families[fam]["summary"]
        print(f"    {fam.upper()}: {f['builds_exact']}/{f['builds_compared']} builds, "
              f"{f['mcnemar_pairs_exact']}/{f['mcnemar_pairs_checked']} pairs, "
              f"full_parity={ok}")
    for sk in skipped:
        print(f"    {sk['family']}: SKIPPED -- {sk['reason'][:60]}")
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--name", default="pi_05_parity")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mode", default="default",
                   choices=["default", "requested", "reference"])
    ap.add_argument("--families", default="ser,fer", help=(
        "comma-separated families to run (default ser,fer). A family whose "
        "test set is absent is recorded in `skipped`, not silently dropped. "
        "Running SER alongside FER also checks that per-sample normalisation "
        "did not change the SER results."))
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    ENV_START = P.environment()
    raise SystemExit(main(a))
