#!/usr/bin/env python3
"""
pi_06  Diagnose the facial dynamic-range build's parity difference.

In the parity check, all speech builds and four of the five original facial
builds match the workstation exactly; fer_dynrange scores 1607 correct on the
Pi against 1613 on the workstation (XNNPACK path), and only the McNemar pairs
involving dynrange differ.

The test file and baseline are shared by all builds, so they are not the cause.
On the workstation this build scores 1613 with XNNPACK and 1606 on reference
kernels, and XNNPACK's dynamic-range (hybrid) kernels do not cover depthwise
convolutions, which make up most of EfficientNet-B0. The hypothesis tested here
is that on aarch64 more of this graph runs on reference kernels inside the
delegate partitions than on x86.

If so, the Pi's `default` and `reference` runs of fer_dynrange should agree
closely, while on x86 they differ by seven samples. fer_fp32 is the control: it
should be identical on both paths on both machines.

Per-sample predictions are saved so disagreements are counted, not inferred.

Output: artifacts/results/pi_06_dynrange_diag_r<NNN>.json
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
import pi_05_parity as parity

BUILDS = ["fer_dynrange", "fer_fp32"]     # subject, then control
MODES = ["default", "reference"]

# The workstation's committed x86 numbers for the same builds, both paths.
X86 = {
    "fer_dynrange": {"delegated": 1613, "reference": 1606},
    "fer_fp32": {"delegated": 1607, "reference": 1607},
}
N = 1948


def main(args) -> int:
    P.reserve_result(args.name, args.run)
    prov = P.provenance_gate()
    ver = P.litert_version()
    if ver != parity.LITERT_PIN:
        sys.exit(f"litert {ver}, pinned {parity.LITERT_PIN}. Refusing.")

    spec = parity.FAMILIES["fer"]
    if not spec["test"].exists():
        sys.exit(f"{spec['test']} not present -- nothing to diagnose.")
    d = np.load(spec["test"])
    Xu8, y = d["X"], d["y"].astype(np.int64)
    if len(y) != N:
        sys.exit(f"FER test set is {len(y)}, expected {N}.")

    models = {m.stem: m for m in P.find_models()}
    print(f"litert {ver}, n={len(y)}, threads={args.threads}")

    runs, preds = {}, {}
    for stem in BUILDS:
        if stem not in models:
            print(f"  {stem}: MODEL ABSENT")
            continue
        for mode in MODES:
            t0 = time.time()
            r = parity.predict(models[stem], Xu8, spec["prep"], mode, args.threads)
            key = f"{stem}/{mode}"
            if not r["ok"]:
                print(f"  {key:32s} FAILED: {str(r['error'])[:60]}")
                runs[key] = {"ok": False, "error": r["error"]}
                continue
            p = np.asarray(r["predictions"])
            preds[key] = p
            n_correct = int((p == y).sum())
            path_kind = "delegated" if mode == "default" else "reference"
            x86 = X86.get(stem, {}).get(path_kind)
            runs[key] = {
                "ok": True,
                "mode": mode,
                "path_kind_expected": path_kind,
                "delegate_partitions": r["delegate_partitions"],
                "plan_nodes": r["plan_nodes"],
                "xnnpack_line_present": r["xnnpack_line_present"],
                "n_correct_pi": n_correct,
                "n_correct_x86": x86,
                "delta_vs_x86": (n_correct - x86) if x86 is not None else None,
                "seconds": round(time.time() - t0, 1),
            }
            print(f"  {key:32s} {n_correct}/{N}  x86={x86}  "
                  f"delta={n_correct - x86:+d}  parts={r['delegate_partitions']}")

    # ---- the actual question: does the Pi's delegated path behave like its own
    #      reference path, on the build whose kernels XNNPACK does not cover?
    cross = {}
    for stem in BUILDS:
        a, b = f"{stem}/default", f"{stem}/reference"
        if a in preds and b in preds:
            same = int((preds[a] == preds[b]).sum())
            cross[stem] = {
                "n_same": same,
                "n_differ": int(N - same),
                "agreement": float(same / N),
                "x86_delegated_vs_reference_delta_samples":
                    X86[stem]["delegated"] - X86[stem]["reference"],
                "pi_delegated_vs_reference_delta_samples":
                    runs[a]["n_correct_pi"] - runs[b]["n_correct_pi"],
            }
            print(f"\n  {stem}: Pi delegated vs Pi reference -- "
                  f"{cross[stem]['n_differ']} of {N} predictions differ "
                  f"({cross[stem]['agreement']*100:.2f}% agree)")

    payload = {
        "item": "parity_diagnosis",
        "script": "scripts/pi/pi_06_dynrange_parity_diag.py",
        "run": args.run,
        "reports_timing": False,
        "diagnoses": "facial parity difference on fer_dynrange (1607 vs 1613)",
        "note": ("Not a parity re-run and does not replace it. Tests "
                 "whether this board's delegated path executes fer_dynrange "
                 "with reference kernels, which is what XNNPACK's missing hybrid "
                 "depthwise coverage would predict. fer_fp32 is the control."),
        "parameters": {"threads": args.threads, "builds": BUILDS,
                       "modes": MODES,
                       "test_set": str(spec["test"].relative_to(P.ROOT)),
                       "preprocessing": spec["prep_note"]},
        "environment_start": ENV_START,
        "provenance": prov,
        "x86_reference_values": X86,
        "runs": runs,
        "delegated_vs_reference": cross,
        "environment_end": P.environment(),
        "void": False,
    }
    path = P.save_result(args.name, payload, args.run)
    print(f"\nwrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--name", default="pi_06_dynrange_diag")
    ap.add_argument("--threads", type=int, default=4)
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    ENV_START = P.environment()
    raise SystemExit(main(a))
