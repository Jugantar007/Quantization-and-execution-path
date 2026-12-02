#!/usr/bin/env python3
"""
pi_04  Thermal behaviour and throttling under sustained load.

Runs one build continuously for --soak seconds (default 900) and answers three
questions:

  1. Does CPU temperature reach a plateau, and at what level?
  2. Does the board throttle? `vcgencmd get_throttled` returns a bit field with
     "now" and "has occurred since boot" halves; both are decoded, because a run
     that throttled once and recovered looks the same as a clean run in a
     temperature trace alone. (The Pi 4 applies a soft limit at 80 C.)
  3. Does latency follow the temperature, and does it level off?

After the load stops, sampling continues through a cooldown phase. How quickly
the board sheds heat decides whether an intermittently used device ever reaches
the steady state measured here.

If the board is warmer than --max-start-temp, the script waits for it to cool
before starting, so the ramp is not truncated.

The CPU governor must be `performance`; under `ondemand` a falling clock would be
indistinguishable from thermal throttling.

Output: artifacts/results/pi_04_thermal_r<NNN>.json (+ timestamped archive)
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

# Pi 4B firmware throttle bits. The low half is "right now", the high half is
# "has happened since boot" -- a run can pass the first and fail the second, and
# only the second survives a recovery.
THROTTLE_BITS = {
    0: "under_voltage_now",
    1: "arm_freq_capped_now",
    2: "currently_throttled",
    3: "soft_temp_limit_now",
    16: "under_voltage_occurred",
    17: "arm_freq_capped_occurred",
    18: "throttling_occurred",
    19: "soft_temp_limit_occurred",
}


def decode_throttled(word: str | None) -> dict:
    """`throttled=0x50000` is not a number anyone should read by eye."""
    if not word:
        return {"raw": word, "decoded": None}
    try:
        val = int(str(word).split("=")[-1].strip(), 16)
    except ValueError:
        return {"raw": word, "decoded": None}
    return {
        "raw": word,
        "value": val,
        "flags": {name: bool(val & (1 << bit)) for bit, name in THROTTLE_BITS.items()},
        "any_now": bool(val & 0xF),
        "any_since_boot": bool(val & 0xF0000),
    }


def sample(t0: float) -> dict:
    return {
        "t_s": round(time.perf_counter() - t0, 2),
        "temp_c": P.cpu_temp_c(),
        "mhz": P.cpu_mhz().get("current_mhz"),
        "governor": P.governor(),
        "throttled": decode_throttled(P.throttled()),
    }


def measure(model_path: str, threads: int, mode: str, soak: float,
            window: float, cooldown: float, cooldown_interval: float,
            warmup: int) -> dict:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    out = {"model": Path(model_path).name, "threads": threads, "mode": mode,
           "soak_requested_s": soak, "window_s": window,
           "cooldown_requested_s": cooldown, "ok": False, "error": None,
           "model_bytes": os.path.getsize(model_path)}

    kw = {"model_path": model_path, "num_threads": threads}
    if mode == "reference":
        kw["experimental_op_resolver_type"] = \
            OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    elif mode == "requested":
        kw["experimental_default_delegate_latest_features"] = True

    out["swap_mb_before"] = P.swap_used_mb()
    out["throttled_before"] = decode_throttled(P.throttled())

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

            t0 = time.perf_counter()
            out["soak_start_sample"] = sample(t0)

            windows = []
            invoke_all = []
            t_end = t0 + soak
            w_start, w_count, w_inv = t0, 0, []

            while True:
                t_now = time.perf_counter()
                if t_now >= t_end:
                    break
                set_t(idx, x)
                a = time.perf_counter()
                invoke_t()
                b = time.perf_counter()
                get_t(oidx)
                c = time.perf_counter()
                w_inv.append((b - a) * 1000.0)
                invoke_all.append((b - a) * 1000.0)
                w_count += 1

                if c - w_start >= window:
                    el = c - w_start
                    s = sample(t0)
                    windows.append({
                        "index": len(windows),
                        "t_start_s": round(w_start - t0, 2),
                        "elapsed_s": round(el, 3),
                        "inferences": w_count,
                        "throughput_ips": round(w_count / el, 3),
                        "invoke_median_ms": round(st.median(w_inv), 4),
                        "invoke_p95_ms": round(sorted(w_inv)[min(len(w_inv) - 1,
                                               int(round(0.95 * (len(w_inv) - 1))))], 4),
                        **s,
                    })
                    w_start, w_count, w_inv = c, 0, []

            out["soak_actual_s"] = round(time.perf_counter() - t0, 2)
            out["windows"] = windows
            out["inferences_total"] = len(invoke_all)
            out["invoke_contamination"] = P.contamination(invoke_all)

            # ---- cooldown: no inference, just watch it shed heat
            cools = []
            tc = time.perf_counter()
            while time.perf_counter() - tc < cooldown:
                cools.append(sample(t0))
                time.sleep(cooldown_interval)
            out["cooldown"] = cools
            out["ok"] = True
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    err = box["text"]
    out["xnnpack_line_present"] = P.XNNPACK_LINE in err
    out["stderr"] = err.strip()[:2000]
    out["swap_mb_after"] = P.swap_used_mb()
    out["throttled_after"] = decode_throttled(P.throttled())

    reasons = []
    sb, sa = out.get("swap_mb_before"), out.get("swap_mb_after")
    if sb is not None and sa is not None and sa > sb:
        reasons.append(f"swap grew {sb} -> {sa} MB")
    for w in out.get("windows", []):
        if w.get("governor") != "performance":
            reasons.append(f"governor was {w.get('governor')!r} at window {w['index']}")
            break
    out["void_reasons"] = reasons
    return out


def analyse(r: dict) -> dict:
    """The three questions, answered from the trace rather than by eye."""
    ws = r.get("windows") or []
    if not ws:
        return {}
    temps = [w["temp_c"] for w in ws if w["temp_c"] is not None]
    tputs = [w["throughput_ips"] for w in ws]
    lats = [w["invoke_median_ms"] for w in ws]

    # Plateau: first window after which temperature never rises more than
    # `tol` above its value there. Reported as a time, or None if it never
    # flattens -- which is itself the answer to question 1.
    tol = 1.0
    plateau_idx = None
    for i in range(len(temps)):
        if all(t <= temps[i] + tol for t in temps[i:]):
            plateau_idx = i
            break

    thr_now = any(w["throttled"].get("any_now") for w in ws if w.get("throttled"))
    thr_boot = any(w["throttled"].get("any_since_boot") for w in ws if w.get("throttled"))
    soft = any((w["throttled"].get("flags") or {}).get("soft_temp_limit_now")
               for w in ws if w.get("throttled"))
    capped = any((w["throttled"].get("flags") or {}).get("arm_freq_capped_now")
                 for w in ws if w.get("throttled"))
    mhz = [w["mhz"] for w in ws if w.get("mhz")]

    n_edge = max(1, len(ws) // 10)
    first = st.median(lats[:n_edge])
    last = st.median(lats[-n_edge:])
    tf, tl = st.median(tputs[:n_edge]), st.median(tputs[-n_edge:])

    return {
        "temp_start_c": temps[0] if temps else None,
        "temp_peak_c": max(temps) if temps else None,
        "temp_end_c": temps[-1] if temps else None,
        "temp_rise_c": round(max(temps) - temps[0], 2) if temps else None,
        "plateau_reached": plateau_idx is not None,
        "plateau_after_s": ws[plateau_idx]["t_start_s"] if plateau_idx is not None else None,
        "plateau_temp_c": temps[plateau_idx] if plateau_idx is not None else None,
        "plateau_tolerance_c": tol,
        "throttled_now_at_any_point": thr_now,
        "throttled_since_boot_flag": thr_boot,
        "soft_temp_limit_hit": soft,
        "arm_freq_capped": capped,
        "mhz_min": min(mhz) if mhz else None,
        "mhz_max": max(mhz) if mhz else None,
        "latency_first_decile_ms": round(first, 4),
        "latency_last_decile_ms": round(last, 4),
        "latency_drift_pct": round(100.0 * (last - first) / first, 3),
        "throughput_first_decile_ips": round(tf, 3),
        "throughput_last_decile_ips": round(tl, 3),
        "throughput_drift_pct": round(100.0 * (tl - tf) / tf, 3),
        "cooldown_temp_start_c": (r["cooldown"][0]["temp_c"] if r.get("cooldown") else None),
        "cooldown_temp_end_c": (r["cooldown"][-1]["temp_c"] if r.get("cooldown") else None),
    }


def run_child(model: Path, threads: int, mode: str, soak: float, window: float,
              cooldown: float, cooldown_interval: float, warmup: int) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "child",
           "--model", str(model), "--threads", str(threads), "--mode", mode,
           "--soak", str(soak), "--window", str(window),
           "--cooldown", str(cooldown),
           "--cooldown-interval", str(cooldown_interval),
           "--warmup", str(warmup)]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=soak + cooldown + 900)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"model": model.name, "ok": False, "crashed": True,
                "returncode": proc.returncode,
                "error": "child produced no parsable result",
                "stderr": proc.stderr.strip()[-3000:]}


def check_governor(allow_ondemand: bool) -> tuple[str | None, bool]:
    gov = P.governor()
    if gov == "performance":
        return gov, False
    if allow_ondemand:
        return gov, True
    sys.exit(
        f"\nCPU governor is {gov!r}, not 'performance'.\n"
        "This run detects thermal throttling by watching the clock fall. Under\n"
        "ondemand a falling clock is the governor doing its job, and the two\n"
        "are indistinguishable from here -- which would make this run answer\n"
        "the opposite of the question it asks. VOID, not slow.\n\n"
        "  echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor\n\n"
        "Re-run once pinned, or pass --allow-ondemand to record a VOID run.")


def check_runtime() -> str:
    ver = P.litert_version()
    if ver is None:
        sys.exit(f"ai_edge_litert is not importable under {sys.executable}.")
    if ver != LITERT_PIN:
        sys.exit(f"litert {ver} but the measurements are pinned to {LITERT_PIN}. Refusing.")
    return ver


def wait_to_cool(max_start: float, max_wait: float) -> dict:
    """Refuse to begin a ramp measurement on a board still hot from the last run."""
    t0 = time.perf_counter()
    start = P.cpu_temp_c()
    waited = []
    while True:
        t = P.cpu_temp_c()
        if t is None or t <= max_start or time.perf_counter() - t0 >= max_wait:
            return {"temp_at_entry_c": start, "temp_at_exit_c": t,
                    "waited_s": round(time.perf_counter() - t0, 1),
                    "target_c": max_start, "reached_target": (t is not None and t <= max_start),
                    "samples": waited}
        waited.append({"t_s": round(time.perf_counter() - t0, 1), "temp_c": t})
        time.sleep(5)


def main(args) -> int:
    P.reserve_result(args.name, args.run)
    prov = P.provenance_gate()
    litert = check_runtime()
    gov, void_gov = check_governor(args.allow_ondemand)

    models = P.find_models()
    want = [m.strip() for m in args.models.split(",") if m.strip()]
    chosen = [m for m in models if m.stem in want]
    missing = set(want) - {m.stem for m in chosen}
    if missing:
        sys.exit(f"models not found: {sorted(missing)}")

    integrity = P.verify_models(chosen)
    bad = [e for e in integrity if e.get("status") in ("EMPTY", "TRUNCATED", "MISMATCH")]
    if bad:
        sys.exit("model integrity check failed -- re-copy the models.")

    order = [m for n in want for m in chosen if m.stem == n]
    print(f"litert {litert}, governor {gov}, {len(order)} build(s), "
          f"soak {args.soak:.0f} s + cooldown {args.cooldown:.0f} s each, "
          f"{args.window:.0f} s windows, threads={args.threads}")
    if void_gov:
        print("  *** GOVERNOR NOT PINNED -- THIS RUN IS VOID ***")

    runs, cools = [], []
    for i, m in enumerate(order, 1):
        c = wait_to_cool(args.max_start_temp, args.max_cool_wait)
        cools.append({"model": m.stem, **c})
        print(f"\n  [{i}/{len(order)}] {m.stem}: entry {c['temp_at_entry_c']} °C -> "
              f"{c['temp_at_exit_c']} °C after {c['waited_s']} s "
              f"(target ≤{args.max_start_temp} °C, reached={c['reached_target']})")

        r = run_child(m, args.threads, args.mode, args.soak, args.window,
                      args.cooldown, args.cooldown_interval, args.warmup)
        r["precool"] = c
        r["analysis"] = analyse(r) if r.get("ok") else {}
        runs.append(r)

        a = r.get("analysis") or {}
        if r.get("ok"):
            print(f"       temp {a['temp_start_c']} -> peak {a['temp_peak_c']} °C "
                  f"(+{a['temp_rise_c']}), plateau={a['plateau_reached']}"
                  + (f" after {a['plateau_after_s']} s at {a['plateau_temp_c']} °C"
                     if a['plateau_reached'] else ""))
            print(f"       throttled now={a['throttled_now_at_any_point']} "
                  f"soft_limit={a['soft_temp_limit_hit']} "
                  f"freq_capped={a['arm_freq_capped']} "
                  f"mhz {a['mhz_min']}–{a['mhz_max']}")
            print(f"       latency drift {a['latency_drift_pct']:+.2f}% "
                  f"({a['latency_first_decile_ms']} -> {a['latency_last_decile_ms']} ms), "
                  f"throughput {a['throughput_drift_pct']:+.2f}%")
            print(f"       cooldown {a['cooldown_temp_start_c']} -> "
                  f"{a['cooldown_temp_end_c']} °C in {args.cooldown:.0f} s")
        else:
            print(f"       FAILED: {str(r.get('error'))[:90]}")

    payload = {
        "item": "thermal",
        "script": "scripts/pi/pi_04_thermal.py",
        "subcommand": "thermal",
        "run": args.run,
        "note": ("Sustained thermal soak with a cooldown phase. Answers whether "
                 "the latency drift seen in shorter runs is a transient toward a "
                 "plateau or the start of throttling."),
        "parameters": {"threads": args.threads, "mode": args.mode,
                       "soak_s": args.soak, "window_s": args.window,
                       "cooldown_s": args.cooldown,
                       "cooldown_interval_s": args.cooldown_interval,
                       "warmup": args.warmup, "seed": SEED,
                       "max_start_temp_c": args.max_start_temp,
                       "models": want},
        "environment_start": ENV_START,
        "provenance": prov,
        "governor_observed": gov,
        "clock_policy": "pinned:performance" if gov == "performance" else f"unpinned:{gov}",
        "throttle_bit_reference": THROTTLE_BITS,
        "swap_used_mb_start": SWAP_START,
        "model_integrity": integrity,
        "precool": cools,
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

    t = sub.add_parser("thermal", help="thermal soak")
    t.add_argument("--run", type=int, required=True)
    t.add_argument("--name", default="pi_04_thermal")
    t.add_argument("--threads", type=int, default=4)
    t.add_argument("--mode", default="default",
                   choices=["default", "requested", "reference"])
    t.add_argument("--soak", type=float, default=900.0)
    t.add_argument("--window", type=float, default=10.0)
    t.add_argument("--cooldown", type=float, default=180.0)
    t.add_argument("--cooldown-interval", type=float, default=5.0)
    t.add_argument("--warmup", type=int, default=20)
    t.add_argument("--max-start-temp", type=float, default=60.0)
    t.add_argument("--max-cool-wait", type=float, default=600.0)
    t.add_argument("--models", default="fer_int8_full_perchannel")
    t.add_argument("--allow-ondemand", action="store_true")

    c = sub.add_parser("child", help="internal")
    c.add_argument("--model", required=True)
    c.add_argument("--threads", type=int, required=True)
    c.add_argument("--mode", required=True)
    c.add_argument("--soak", type=float, required=True)
    c.add_argument("--window", type=float, required=True)
    c.add_argument("--cooldown", type=float, required=True)
    c.add_argument("--cooldown-interval", type=float, required=True)
    c.add_argument("--warmup", type=int, required=True)
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.cmd == "child":
        print(json.dumps(measure(a.model, a.threads, a.mode, a.soak, a.window,
                                 a.cooldown, a.cooldown_interval, a.warmup),
                         default=str))
        raise SystemExit(0)
    ENV_START = P.environment()
    SWAP_START = P.swap_used_mb()
    raise SystemExit(main(a))
