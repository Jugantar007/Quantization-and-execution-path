#!/usr/bin/env python3
"""
pi_02  Memory footprint per format on the Raspberry Pi.

Measures the memory a running process actually uses, rather than inferring it
from tensor data types.

Measured per build
  model_bytes            size of the .tflite file on disk
  rss_after_ctor         resident set after Interpreter(), before tensor allocation
  rss_after_alloc        resident set after allocate_tensors()
  rss_after_invoke       resident set after one invoke() (some buffers are lazy)
  peak_rss               VmHWM / ru_maxrss: the high-water mark, the number that
                         decides whether a 2 GB board can run the model
  declared_tensor_bytes  sum of every tensor's shape x itemsize; an upper bound on
                         the arena, since TFLite reuses buffers

One model per child process: RSS is cumulative within a process and freed pages
are not returned to the OS promptly, so measuring several builds in one process
would attribute the running high-water mark to whichever came last.

No timing is reported, so the CPU governor is recorded but does not void the run.

Output: artifacts/results/pi_02_memory_r<NNN>.json (+ timestamped archive)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pi_common as P

LITERT_PIN = "2.1.4"
SEED = 1234


# ------------------------------------------------------------------- probes
def rss_kb() -> int | None:
    """Current resident set, KB, from /proc/self/status."""
    txt = P._read("/proc/self/status") or ""
    for line in txt.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


def peak_rss_kb() -> int | None:
    """High-water resident set, KB. VmHWM, cross-checked against ru_maxrss."""
    txt = P._read("/proc/self/status") or ""
    for line in txt.splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return None


def ru_maxrss_kb() -> int:
    """getrusage high-water mark. KB on Linux (bytes on macOS -- Linux only here)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


# -------------------------------------------------------------- child measure
def measure(model_path: str, threads: int, mode: str) -> dict:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    out = {"model": Path(model_path).name, "threads": threads, "mode": mode,
           "ok": False, "error": None,
           "model_bytes": os.path.getsize(model_path)}

    kw = {"model_path": model_path, "num_threads": threads}
    if mode == "reference":
        kw["experimental_op_resolver_type"] = \
            OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    elif mode == "requested":
        kw["experimental_default_delegate_latest_features"] = True

    out["swap_mb_before"] = P.swap_used_mb()
    out["temp_c_before"] = P.cpu_temp_c()

    # Baseline is taken after numpy and litert are imported, so the figures
    # below are the model's cost and not the runtime's. The runtime's own cost
    # is reported separately as rss_baseline.
    base_rss = rss_kb()
    t0 = time.perf_counter()

    with P.capture_stderr() as box:
        try:
            interp = Interpreter(**kw)
            rss_ctor = rss_kb()

            interp.allocate_tensors()
            rss_alloc = rss_kb()

            det = interp._get_ops_details()
            parts = [d for d in det if d["op_name"] == "DELEGATE"]
            inp = interp.get_input_details()[0]
            od = interp.get_output_details()[0]

            # Declared tensor bytes: the arena's upper bound before sharing.
            declared = 0
            unknown_shape = 0
            for t in interp.get_tensor_details():
                shape = t.get("shape")
                if shape is None or len(shape) == 0:
                    unknown_shape += 1
                    continue
                dims = [int(d) for d in shape]
                if any(d <= 0 for d in dims):
                    unknown_shape += 1
                    continue
                try:
                    declared += int(np.prod(dims)) * np.dtype(t["dtype"]).itemsize
                except Exception:
                    unknown_shape += 1

            rng = np.random.default_rng(SEED)
            shape = [d if d > 0 else 1 for d in inp["shape"]]
            if inp["dtype"] in (np.int8, np.uint8):
                lo, hi = (-128, 128) if inp["dtype"] == np.int8 else (0, 256)
                x = rng.integers(lo, hi, size=shape).astype(inp["dtype"])
            else:
                x = rng.random(shape).astype(inp["dtype"])

            interp.set_tensor(inp["index"], x)
            interp.invoke()
            y = interp.get_tensor(od["index"])
            rss_invoke = rss_kb()

            out.update({
                "ok": True,
                "delegate_partitions": len(parts),
                "plan_nodes": len(det),
                "input_dtype": np.dtype(inp["dtype"]).name,
                "output_finite": bool(np.all(np.isfinite(y))),
                "n_tensors": len(interp.get_tensor_details()),
                "tensors_with_unknown_shape": unknown_shape,
                "declared_tensor_bytes": declared,
                "rss_baseline_kb": base_rss,
                "rss_after_ctor_kb": rss_ctor,
                "rss_after_alloc_kb": rss_alloc,
                "rss_after_invoke_kb": rss_invoke,
                "ctor_delta_kb": (rss_ctor - base_rss) if None not in (rss_ctor, base_rss) else None,
                "alloc_delta_kb": (rss_alloc - rss_ctor) if None not in (rss_alloc, rss_ctor) else None,
                "invoke_delta_kb": (rss_invoke - rss_alloc) if None not in (rss_invoke, rss_alloc) else None,
            })
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    err = box["text"]
    out["xnnpack_line_present"] = P.XNNPACK_LINE in err
    out["xnnpack_runtime_failure"] = "failed to create XNNPACK runtime" in err
    out["stderr"] = err.strip()[:2000]

    out["peak_rss_kb"] = peak_rss_kb()
    out["ru_maxrss_kb"] = ru_maxrss_kb()
    out["swap_mb_after"] = P.swap_used_mb()
    out["temp_c_after"] = P.cpu_temp_c()
    out["throttled_after"] = P.throttled()
    out["governor"] = P.governor()
    # Operational only. This script reports no timing -- see module docstring.
    out["wall_seconds_operational"] = round(time.perf_counter() - t0, 3)

    if mode == "reference" and out.get("ok"):
        if out.get("delegate_partitions") or out["xnnpack_line_present"]:
            out["ok"] = False
            out["error"] = ("BASELINE GATE FAILED: reference mode produced a "
                            f"delegate ({out.get('delegate_partitions')} partitions)")

    reasons = []
    sb, sa = out.get("swap_mb_before"), out.get("swap_mb_after")
    if sb is not None and sa is not None and sa > sb:
        reasons.append(f"swap grew {sb} -> {sa} MB during this config")
    out["void_reasons"] = reasons
    return out


def run_child(model: Path, threads: int, mode: str, timeout: float) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "child",
           "--model", str(model), "--threads", str(threads), "--mode", mode]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"model": model.name, "threads": threads, "mode": mode,
                "ok": False, "crashed": True, "returncode": proc.returncode,
                "xnnpack_runtime_failure":
                    "failed to create XNNPACK runtime" in proc.stderr,
                "error": "child produced no parsable result",
                "stderr": proc.stderr.strip()[-3000:]}


def check_runtime() -> str:
    ver = P.litert_version()
    if ver is None:
        sys.exit(f"ai_edge_litert is not importable under {sys.executable}.\n"
                 "The Pi scripts run from the pinned venv:\n"
                 "  ~/research/.venv-pi/bin/python scripts/pi/pi_02_memory.py ...\n"
                 "Refusing to measure.")
    if ver != LITERT_PIN:
        sys.exit(f"litert {ver} but the measurements are pinned to {LITERT_PIN}. "
                 "Refusing to measure.")
    return ver


def main(args) -> int:
    P.reserve_result(args.name, args.run)
    prov = P.provenance_gate()
    litert = check_runtime()

    models = P.find_models()
    if args.models:
        want = {m.strip() for m in args.models.split(",") if m.strip()}
        models = [m for m in models if m.stem in want or m.name in want]
    if not models:
        sys.exit("no models matched")

    integrity = P.verify_models(models)
    bad = [e for e in integrity
           if e.get("status") in ("EMPTY", "TRUNCATED", "MISMATCH")]
    if bad:
        for e in bad:
            print(f"  {e['name']}: {e['status']}", file=sys.stderr)
        sys.exit("model integrity check failed -- re-copy the models.")

    gov = P.governor()
    print(f"litert {litert}, {len(models)} models, mode={args.mode}, "
          f"threads={args.threads}, repeats={args.repeats}")
    print(f"governor: {gov} -- recorded, not a void condition here "
          f"(no timing is reported; see module docstring)\n")

    runs = []
    for m in sorted(models):
        for rep in range(args.repeats):
            r = run_child(m, args.threads, args.mode, args.timeout)
            r["repeat"] = rep
            runs.append(r)
            if r.get("ok"):
                print(f"  {m.stem:32s} rep{rep}  "
                      f"peak {r['peak_rss_kb'] / 1024:8.1f} MB  "
                      f"model {r['model_bytes'] / 1024 / 1024:6.2f} MB  "
                      f"ctor +{(r['ctor_delta_kb'] or 0) / 1024:7.1f}  "
                      f"alloc +{(r['alloc_delta_kb'] or 0) / 1024:7.1f} MB  "
                      f"parts={r.get('delegate_partitions')}"
                      + ("  VOID" if r.get("void_reasons") else ""))
            else:
                print(f"  {m.stem:32s} rep{rep}  FAILED: {r.get('error')}")

    payload = {
        "item": "memory",
        "script": "scripts/pi/pi_02_memory.py",
        "subcommand": "memory",
        "run": args.run,
        "reports_timing": False,
        "note": ("Peak RSS, arena and model size per format. One model per child "
                 "process -- RSS is cumulative and a shared process would "
                 "misattribute every figure after the first. No timing is "
                 "reported, so the governor is recorded but does not void."),
        "parameters": {"threads": args.threads, "mode": args.mode,
                       "repeats": args.repeats, "seed": SEED},
        "environment_start": ENV_START,
        "provenance": prov,
        "governor_observed": gov,
        "clock_policy": f"recorded:{gov}" if gov else "recorded:unreadable",
        "clock_note": ("no timing is reported; CPU frequency does not affect "
                       "resident set size. Recorded, not gated on."),
        "model_integrity": integrity,
        "swap_used_mb_start": SWAP_START,
        "runs": runs,
    }
    payload["swap_used_mb_end"] = P.swap_used_mb()
    payload["environment_end"] = P.environment()
    payload["void"] = any(r.get("void_reasons") for r in runs)

    path = P.save_result(args.name, payload, args.run)
    ok = sum(1 for r in runs if r.get("ok"))
    print(f"\n{ok}/{len(runs)} ok, void={payload['void']}")
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("memory", help="peak RSS / arena / model size")
    m.add_argument("--run", type=int, required=True)
    m.add_argument("--name", default="pi_02_memory")
    m.add_argument("--threads", type=int, default=4)
    m.add_argument("--mode", default="default",
                   choices=["default", "requested", "reference"])
    m.add_argument("--repeats", type=int, default=3)
    m.add_argument("--models", default=None,
                   help="comma-separated stems; default is all 21")
    m.add_argument("--timeout", type=float, default=300.0)

    c = sub.add_parser("child", help="internal -- one model, one process")
    c.add_argument("--model", required=True)
    c.add_argument("--threads", type=int, required=True)
    c.add_argument("--mode", required=True)
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.cmd == "child":
        print(json.dumps(measure(a.model, a.threads, a.mode), default=str))
        raise SystemExit(0)
    if platform.system() != "Linux":
        sys.exit("The RSS probes read /proc and are Linux-only; this is a "
                 "Raspberry Pi measurement.")
    ENV_START = P.environment()
    SWAP_START = P.swap_used_mb()
    raise SystemExit(main(a))
