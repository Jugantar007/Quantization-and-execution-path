#!/usr/bin/env python3
"""
pi_03  Sustained throughput on the Raspberry Pi.

pi_01 measures single-inference latency after the board has settled. This
script measures how many inferences per second the board sustains continuously,
and whether that rate holds.

Each build runs for a fixed wall-clock duration, split into windows, and
throughput is reported per window as well as overall, so a rate that decays is
visible as such.

Timed region: set_tensor + invoke + get_tensor, which is what a deployment pays
per input. invoke() alone is recorded as well, for comparison with pi_01.

The CPU governor must be `performance`; --allow-ondemand records a void run
(pipeline checks only).

Output: artifacts/results/pi_03_throughput_r<NNN>.json (+ timestamped archive)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pi_common as P

LITERT_PIN = "2.1.4"
SEED = 1234

# The six builds used in the thread sweep, so throughput rows can be compared
# with the latency rows directly.
SUBSET = ["fer_fp32", "fer_dynrange", "fer_int8_full_perchannel",
          "ser_fp32", "ser_dynrange", "ser_int8_full_perchannel"]


def summarise(v: list[float]) -> dict:
    if not v:
        return {}
    s = sorted(v)

    def pct(p):
        return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]
    return {"n": len(v), "mean": round(st.mean(v), 4),
            "median": round(st.median(v), 4),
            "stdev": round(st.stdev(v), 4) if len(v) > 1 else 0.0,
            "min": round(s[0], 4), "max": round(s[-1], 4),
            "p95": round(pct(95), 4), "p99": round(pct(99), 4)}


def measure(model_path: str, threads: int, mode: str, duration: float,
            window: float, warmup: int) -> dict:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    out = {"model": Path(model_path).name, "threads": threads, "mode": mode,
           "duration_requested_s": duration, "window_s": window,
           "warmup": warmup, "ok": False, "error": None,
           "model_bytes": os.path.getsize(model_path)}

    kw = {"model_path": model_path, "num_threads": threads}
    if mode == "reference":
        kw["experimental_op_resolver_type"] = \
            OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    elif mode == "requested":
        kw["experimental_default_delegate_latest_features"] = True

    out["swap_mb_before"] = P.swap_used_mb()
    out["temp_c_before"] = P.cpu_temp_c()
    out["governor_before"] = P.governor()

    with P.capture_stderr() as box:
        try:
            interp = Interpreter(**kw)
            interp.allocate_tensors()
            det = interp._get_ops_details()
            parts = [d for d in det if d["op_name"] == "DELEGATE"]
            inp, od = interp.get_input_details()[0], interp.get_output_details()[0]

            rng = np.random.default_rng(SEED)
            shape = [d if d > 0 else 1 for d in inp["shape"]]
            if inp["dtype"] in (np.int8, np.uint8):
                lo, hi = (-128, 128) if inp["dtype"] == np.int8 else (0, 256)
                x = rng.integers(lo, hi, size=shape).astype(inp["dtype"])
            else:
                x = rng.random(shape).astype(inp["dtype"])

            out["delegate_partitions"] = len(parts)
            out["plan_nodes"] = len(det)
            out["input_dtype"] = np.dtype(inp["dtype"]).name

            set_t, invoke_t, get_t = interp.set_tensor, interp.invoke, interp.get_tensor
            idx, oidx = inp["index"], od["index"]

            for _ in range(warmup):
                set_t(idx, x); invoke_t(); get_t(oidx)

            invoke_ms, e2e_ms = [], []
            windows = []
            t_start = time.perf_counter()
            t_end = t_start + duration
            w_start = t_start
            w_count = 0
            w_invoke = []

            while True:
                t0 = time.perf_counter()
                if t0 >= t_end:
                    break
                set_t(idx, x)
                t1 = time.perf_counter()
                invoke_t()
                t2 = time.perf_counter()
                get_t(oidx)
                t3 = time.perf_counter()

                invoke_ms.append((t2 - t1) * 1000.0)
                e2e_ms.append((t3 - t0) * 1000.0)
                w_invoke.append((t2 - t1) * 1000.0)
                w_count += 1

                if t3 - w_start >= window:
                    elapsed = t3 - w_start
                    windows.append({
                        "index": len(windows),
                        "t_start_s": round(w_start - t_start, 3),
                        "elapsed_s": round(elapsed, 3),
                        "inferences": w_count,
                        "throughput_ips": round(w_count / elapsed, 3),
                        "invoke_median_ms": round(st.median(w_invoke), 4),
                        "temp_c": P.cpu_temp_c(),
                        "throttled": P.throttled(),
                        "governor": P.governor(),
                    })
                    w_start, w_count, w_invoke = t3, 0, []

            total_elapsed = time.perf_counter() - t_start

            out.update({
                "ok": True,
                "duration_actual_s": round(total_elapsed, 3),
                "inferences_total": len(e2e_ms),
                "throughput_ips_overall": round(len(e2e_ms) / total_elapsed, 3),
                "windows": windows,
                "invoke_ms": summarise(invoke_ms),
                "e2e_ms": summarise(e2e_ms),
                "invoke_ms_raw": invoke_ms,
                "e2e_ms_raw": e2e_ms,
                "invoke_contamination": P.contamination(invoke_ms),
            })

            # Drift across the run, measured on windows rather than iterations:
            # pi_01 removes this transient by design, so it cannot report it.
            if len(windows) >= 2:
                first, last = windows[0], windows[-1]
                out["throughput_first_window_ips"] = first["throughput_ips"]
                out["throughput_last_window_ips"] = last["throughput_ips"]
                out["throughput_drift_pct"] = round(
                    100.0 * (last["throughput_ips"] - first["throughput_ips"])
                    / first["throughput_ips"], 3)
                best = max(w["throughput_ips"] for w in windows)
                worst = min(w["throughput_ips"] for w in windows)
                out["throughput_best_ips"] = best
                out["throughput_worst_ips"] = worst
                out["throughput_spread_pct"] = round(100.0 * (best - worst) / best, 3)
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    err = box["text"]
    out["xnnpack_line_present"] = P.XNNPACK_LINE in err
    out["xnnpack_runtime_failure"] = "failed to create XNNPACK runtime" in err
    out["stderr"] = err.strip()[:2000]
    out["swap_mb_after"] = P.swap_used_mb()
    out["temp_c_after"] = P.cpu_temp_c()
    out["throttled_after"] = P.throttled()
    out["governor_after"] = P.governor()

    reasons = []
    sb, sa = out.get("swap_mb_before"), out.get("swap_mb_after")
    if sb is not None and sa is not None and sa > sb:
        reasons.append(f"swap grew {sb} -> {sa} MB during this config")
    for g in (out.get("governor_before"), out.get("governor_after")):
        if g != "performance":
            reasons.append(f"governor was {g!r}, not 'performance', during this config")
            break
    for w in out.get("windows", []):
        if w.get("governor") != "performance":
            reasons.append(f"governor was {w.get('governor')!r} at window {w['index']}")
            break
    out["void_reasons"] = reasons
    return out


def run_child(model: Path, threads: int, mode: str, duration: float,
              window: float, warmup: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "child",
           "--model", str(model), "--threads", str(threads), "--mode", mode,
           "--duration", str(duration), "--window", str(window),
           "--warmup", str(warmup)]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=duration + 600)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"model": model.name, "threads": threads, "mode": mode,
                "ok": False, "crashed": True, "returncode": proc.returncode,
                "error": "child produced no parsable result",
                "stderr": proc.stderr.strip()[-3000:]}


def check_governor(allow_ondemand: bool) -> tuple[str | None, bool]:
    """This is a timing and the Pi has a governor, so `performance` is required.

    Unlike pi_01, there is no x86 branch: throughput and thermal runs are Pi-only
    (they measure a passively cooled board under sustained load), so an
    unreadable governor is a fault and is refused.
    """
    gov = P.governor()
    if gov == "performance":
        return gov, False
    if allow_ondemand:
        return gov, True
    sys.exit(
        f"\nCPU governor is {gov!r}, not 'performance'.\n"
        "This is a sustained-throughput timing: under ondemand the windows would\n"
        "record the scaler's behaviour rather than the model's. VOID, not slow.\n\n"
        "  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor\n\n"
        "The pin needs sudo in an interactive terminal. Re-run once\n"
        "pinned, or pass --allow-ondemand to record a run marked VOID.")


def check_runtime() -> str:
    ver = P.litert_version()
    if ver is None:
        sys.exit(f"ai_edge_litert is not importable under {sys.executable}.\n"
                 "  ~/research/.venv-pi/bin/python scripts/pi/pi_03_throughput.py ...")
    if ver != LITERT_PIN:
        sys.exit(f"litert {ver} but the measurements are pinned to {LITERT_PIN}. Refusing.")
    return ver


def main(args) -> int:
    P.reserve_result(args.name, args.run)
    prov = P.provenance_gate()
    litert = check_runtime()
    gov, void_gov = check_governor(args.allow_ondemand)

    models = P.find_models()
    want = ([m.strip() for m in args.models.split(",") if m.strip()]
            if args.models else SUBSET)
    chosen = [m for m in models if m.stem in want]
    missing = set(want) - {m.stem for m in chosen}
    if missing:
        sys.exit(f"models not found: {sorted(missing)}")

    integrity = P.verify_models(chosen)
    bad = [e for e in integrity if e.get("status") in ("EMPTY", "TRUNCATED", "MISMATCH")]
    if bad:
        for e in bad:
            print(f"  {e['name']}: {e['status']}", file=sys.stderr)
        sys.exit("model integrity check failed -- re-copy the models.")

    order = [m for n in want for m in chosen if m.stem == n]
    print(f"litert {litert}, governor {gov}, {len(order)} builds, "
          f"{args.duration:.0f} s each in {args.window:.0f} s windows, "
          f"threads={args.threads}, settle={args.settle:.0f} s")
    if void_gov:
        print("  *** GOVERNOR NOT PINNED -- THIS RUN IS VOID ***")
    print()

    runs = []
    for i, m in enumerate(order, 1):
        if args.settle and i > 1:
            time.sleep(args.settle)
        r = run_child(m, args.threads, args.mode, args.duration,
                      args.window, args.warmup)
        runs.append(r)
        if r.get("ok"):
            con = r.get("invoke_contamination") or {}
            noise = ("" if con.get("verdict") in (None, "quiet")
                     else f"  [{con['verdict'].upper()} p95/med={con['p95_over_median']}]")
            print(f"  [{i}/{len(order)}] {m.stem:<30} "
                  f"{r['throughput_ips_overall']:8.2f} ips overall   "
                  f"first {r.get('throughput_first_window_ips', float('nan')):7.2f} -> "
                  f"last {r.get('throughput_last_window_ips', float('nan')):7.2f}  "
                  f"drift {r.get('throughput_drift_pct', float('nan')):+6.2f}%  "
                  f"{r['temp_c_before']}->{r['temp_c_after']}°C"
                  f"{'  VOID' if r.get('void_reasons') else ''}{noise}")
        else:
            print(f"  [{i}/{len(order)}] {m.stem:<30} FAILED: {str(r.get('error'))[:70]}")

    payload = {
        "item": "throughput",
        "script": "scripts/pi/pi_03_throughput.py",
        "subcommand": "throughput",
        "run": args.run,
        "note": ("Sustained throughput, duration-based and windowed. Throughput "
                 "is end-to-end (set_tensor+invoke+get_tensor), which is what a "
                 "deployment pays per image; invoke() alone is recorded "
                 "alongside for comparison with the latency runs."),
        "parameters": {"threads": args.threads, "mode": args.mode,
                       "duration_s": args.duration, "window_s": args.window,
                       "warmup": args.warmup, "settle_s": args.settle,
                       "seed": SEED, "subset": want},
        "environment_start": ENV_START,
        "provenance": prov,
        "governor_observed": gov,
        "clock_policy": "pinned:performance" if gov == "performance" else f"unpinned:{gov}",
        "swap_used_mb_start": SWAP_START,
        "model_integrity": integrity,
        "runs": runs,
    }
    payload["swap_used_mb_end"] = P.swap_used_mb()
    payload["environment_end"] = P.environment()
    payload["void"] = void_gov or any(r.get("void_reasons") for r in runs)

    path = P.save_result(args.name, payload, args.run)
    ok = sum(1 for r in runs if r.get("ok"))
    print(f"\n{ok}/{len(runs)} ok, void={payload['void']}")
    print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("throughput", help="sustained throughput")
    t.add_argument("--run", type=int, required=True)
    t.add_argument("--name", default="pi_03_throughput")
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--mode", default="default",
                   choices=["default", "requested", "reference"])
    t.add_argument("--duration", type=float, default=60.0,
                   help="seconds of continuous inference per build")
    t.add_argument("--window", type=float, default=5.0,
                   help="throughput reporting window, seconds")
    t.add_argument("--warmup", type=int, default=20)
    t.add_argument("--settle", type=float, default=60.0,
                   help="seconds between builds, as in pi_01")
    t.add_argument("--models", default=None)
    t.add_argument("--allow-ondemand", action="store_true")

    c = sub.add_parser("child", help="internal")
    c.add_argument("--model", required=True)
    c.add_argument("--threads", type=int, required=True)
    c.add_argument("--mode", required=True)
    c.add_argument("--duration", type=float, required=True)
    c.add_argument("--window", type=float, required=True)
    c.add_argument("--warmup", type=int, required=True)
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.cmd == "child":
        print(json.dumps(measure(a.model, a.threads, a.mode, a.duration,
                                 a.window, a.warmup), default=str))
        raise SystemExit(0)
    ENV_START = P.environment()
    SWAP_START = P.swap_used_mb()
    raise SystemExit(main(a))
