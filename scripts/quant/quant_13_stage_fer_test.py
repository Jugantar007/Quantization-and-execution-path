"""quant_13  Stage the frozen facial test set as a portable .npz file.

outputs/FER/fer_split.json stores paths into the raw dataset, which is not
tracked and is not on the Raspberry Pi. This script stores the 1948 test images
in one file so the Pi can check accuracy parity for the facial model, as it
already can for the speech model with outputs/SER/ser_test_set.npz.

Storage is uint8 and lossless. quant_02's loader resizes in PIL in the uint8
domain and then applies /255 and the ImageNet mean/std in float32, which
represents every value exactly. Storing the resized uint8 array and normalising
at load time is therefore bit-identical to storing float32 (293 MB uncompressed
instead of 1.17 GB). A loader on the Pi must apply the mean/std as well as /255.

Row order is the McNemar pairing order. Two copies of fer_split.json exist
(artifacts/cache, with machine-specific paths, and outputs/FER, repository-
relative); `build` checks that they agree on (file name, label) row by row
before using the repository copy.

`verify` reproduces the correct-prediction counts in
quant_format_evaluation_xnnpack.json for all five facial builds on the
workstation, so a faulty test file is caught before it reaches the Pi. Counts
are compared rather than rounded percentages.

Output: outputs/FER/fer_test_set.npz
        artifacts/results/quant_13_stage_fer_test.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # repo/src: config.py, common.py

import config as C

ROOT = Path(__file__).resolve().parents[2]
SPLIT_OUT = ROOT / "outputs" / "FER" / "fer_split.json"
SPLIT_CACHE = C.CACHE / "fer_split.json"
NPZ = ROOT / "outputs" / "FER" / "fer_test_set.npz"
BASELINE = ROOT / "outputs" / "quant" / "quant_format_evaluation_xnnpack.json"
RESULT = ROOT / "artifacts" / "results" / "quant_13_stage_fer_test.json"

MEAN = np.array(C.IMAGENET_MEAN, dtype=np.float32)
STD = np.array(C.IMAGENET_STD, dtype=np.float32)
N_EXPECTED = C.EXPECTED_N_TEST["fer"]

FER_BUILDS = ["fp32", "fp16", "dynrange",
              "int8_full_perchannel", "int8_full_pertensor"]


def _rows(split_path: Path, key: str) -> list:
    d = json.loads(split_path.read_text())
    return d[key]["test"] if key in d else d["test"]


def check_split_agreement() -> dict:
    """The outputs split must be the cache split with a different root.

    Row order is the McNemar pairing order (see module docstring).
    """
    cache = _rows(SPLIT_CACHE, "files")
    outs = _rows(SPLIT_OUT, "files")
    a = [(Path(str(p).replace("\\", "/")).name, int(l)) for p, l in cache]
    b = [(Path(str(p)).name, int(l)) for p, l in outs]
    if len(a) != len(b) or a != b:
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y][:5]
        sys.exit(f"split files disagree on (basename,label): {len(a)} vs {len(b)} "
                 f"rows, first mismatches at {bad}. The npz row order is the "
                 f"McNemar pairing order -- refusing to build.")
    return {"rows": len(a), "order_and_labels_identical": True,
            "cache_split": str(SPLIT_CACHE.relative_to(ROOT)),
            "outputs_split": str(SPLIT_OUT.relative_to(ROOT))}


def build() -> dict:
    from PIL import Image

    agree = check_split_agreement()
    rows = _rows(SPLIT_OUT, "files")
    if len(rows) != N_EXPECTED:
        sys.exit(f"FER test split is {len(rows)}, expected {N_EXPECTED} "
                 f"(the test set is frozen). Refusing to build.")

    resample = getattr(Image, C.FER_RESIZE_FILTER)
    X = np.empty((len(rows), 224, 224, 3), dtype=np.uint8)
    y = np.empty(len(rows), dtype=np.int64)

    missing = []
    step = max(1, len(rows) // 20)
    t0 = time.time()
    for i, (p, lbl) in enumerate(rows):
        fp = ROOT / p
        if not fp.exists():
            missing.append(p)
            continue
        # Identical to quant_02:load_fer_test up to the dtype the array is
        # taken in -- convert, resize with the SAME filter, then stop before
        # /255 and the mean/std, which the Pi applies at load.
        X[i] = np.asarray(Image.open(fp).convert("RGB")
                          .resize((224, 224), resample), dtype=np.uint8)
        y[i] = int(lbl)
        if (i + 1) % step == 0:
            print(f"\r    build FER test: {i+1}/{len(rows)}", end="", flush=True)
    print(f"\r    build FER test: {len(rows)}/{len(rows)}", flush=True)

    if missing:
        sys.exit(f"{len(missing)} FER test image(s) did not resolve, first: "
                 f"{missing[:3]}. Refusing to write a partial test set.")

    NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, X=X, y=y)
    blob = NPZ.read_bytes()

    return {
        "npz": str(NPZ.relative_to(ROOT)),
        "split_agreement": agree,
        "n": int(len(rows)),
        "X_shape": list(X.shape), "X_dtype": str(X.dtype),
        "y_shape": list(y.shape), "y_dtype": str(y.dtype),
        "label_counts": {int(k): int(v) for k, v in
                         zip(*np.unique(y, return_counts=True))},
        "resize_filter": C.FER_RESIZE_FILTER,
        "bytes": len(blob),
        "bytes_uncompressed": int(X.nbytes + y.nbytes),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "build_seconds": round(time.time() - t0, 1),
        "preprocessing_note": (
            "X is the post-resize uint8 image. The Pi must apply "
            "X.astype(float32)/255.0 then (a-IMAGENET_MEAN)/IMAGENET_STD. "
            "SER's npz needs only /255 -- FER additionally needs mean/std."),
    }


def load_from_npz() -> tuple:
    d = np.load(NPZ)
    X = (d["X"].astype(np.float32) / 255.0 - MEAN) / STD
    return X, d["y"]


def check_bit_identity(n_probe: int = 24) -> dict:
    """Assert the uint8 round-trip equals quant_02's float32 path exactly.

    The docstring argues float32 represents 0-255 exactly; this measures it on
    real images rather than trusting the argument.
    """
    from PIL import Image
    rows = _rows(SPLIT_OUT, "files")
    resample = getattr(Image, C.FER_RESIZE_FILTER)
    idx = np.linspace(0, len(rows) - 1, n_probe).astype(int)
    d = np.load(NPZ)
    worst = 0.0
    for i in idx:
        p = ROOT / rows[int(i)][0]
        img = Image.open(p).convert("RGB").resize((224, 224), resample)
        direct = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        viaz = (d["X"][int(i)].astype(np.float32) / 255.0 - MEAN) / STD
        worst = max(worst, float(np.abs(direct - viaz).max()))
    return {"probed": int(n_probe), "max_abs_diff": worst,
            "bit_identical": worst == 0.0}


def verify(threads: int) -> dict:
    if os.environ.get("QUANT_XNNPACK") != "1":
        sys.exit("verify must run on the delegated path: set QUANT_XNNPACK=1.\n"
                 "The baseline is quant_format_evaluation_xnnpack.json; mixing the two "
                 "execution paths would produce false mismatches.")
    from common import run_tflite, USE_XNNPACK
    if not USE_XNNPACK:
        sys.exit("common.USE_XNNPACK is False despite QUANT_XNNPACK=1.")

    ident = check_bit_identity()
    if not ident["bit_identical"]:
        sys.exit(f"uint8 round-trip is NOT bit-identical to quant_02's float32 "
                 f"path (max abs diff {ident['max_abs_diff']}). Refusing to "
                 f"claim the npz is equivalent.")

    X, y = load_from_npz()
    if len(X) != N_EXPECTED:
        sys.exit(f"npz holds {len(X)} samples, expected {N_EXPECTED}.")

    base = json.loads(BASELINE.read_text())["fer"]
    out, preds = {}, {}
    for fmt in FER_BUILDS:
        path = C.MODELS / f"fer_{fmt}.tflite"
        if not path.exists():
            out[fmt] = {"error": f"missing {path.name}"}
            continue
        t0 = time.time()
        P = run_tflite(path, X, f"fer/{fmt}", num_threads=threads)
        pred = P.argmax(1)
        preds[fmt] = pred
        n_correct = int((pred == y).sum())

        b = base.get(fmt, {})
        base_acc = b.get("accuracy")
        base_correct = int(round(base_acc * N_EXPECTED)) if base_acc is not None else None
        out[fmt] = {
            "n_correct_npz": n_correct,
            "n_correct_baseline": base_correct,
            "delta_samples": (n_correct - base_correct) if base_correct is not None else None,
            "exact_match": (base_correct is not None and n_correct == base_correct),
            "accuracy_npz": n_correct / N_EXPECTED,
            "accuracy_baseline": base_acc,
            "comparison_granularity": f"correct counts out of {N_EXPECTED}",
            "seconds": round(time.time() - t0, 1),
        }
        r = out[fmt]
        tag = "EXACT" if r["exact_match"] else f"{r['delta_samples']:+d} sample(s)"
        print(f"  fer/{fmt:<24} {n_correct}/{N_EXPECTED} vs baseline "
              f"{base_correct}  {tag}  ({r['seconds']}s)")

    np.savez_compressed(ROOT / "artifacts" / "cache" / "fer_npz_verify_preds.npz",
                        **{k: v for k, v in preds.items()})
    exact = [f for f, r in out.items() if r.get("exact_match")]
    return {"bit_identity": ident, "threads": threads,
            "path": "delegated (QUANT_XNNPACK=1)",
            "baseline_file": str(BASELINE.relative_to(ROOT)),
            "per_format": out,
            "n_exact": len(exact), "n_compared": len(FER_BUILDS),
            "all_exact": len(exact) == len(FER_BUILDS)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "verify", "both"], default="both",
                    nargs="?")
    ap.add_argument("--threads", type=int, default=8,
                    help="baseline was taken at 8 threads; argmax is thread-"
                         "independent but the run records what it used")
    a = ap.parse_args()

    payload = {"script": "scripts/quant/quant_13_stage_fer_test.py", "cmd": a.cmd,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if a.cmd in ("build", "both"):
        payload["build"] = build()
        print(f"  wrote {payload['build']['npz']} "
              f"({payload['build']['bytes']/1e6:.1f} MB compressed, "
              f"{payload['build']['bytes_uncompressed']/1e6:.0f} MB raw)")
    if a.cmd in ("verify", "both"):
        payload["verify"] = verify(a.threads)

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(payload, indent=2, default=str))
    print(f"\n  wrote {RESULT.relative_to(ROOT)}")

    v = payload.get("verify")
    if v and not v["all_exact"]:
        print("  NPZ DOES NOT REPRODUCE THE BASELINE -- do not transfer it",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
