"""
pi_01  Per-format inference latency on the Raspberry Pi.

Platform notes this script accounts for
  * On the Pi, the default interpreter applies XNNPACK, so the sweep measures
    the `default` mode, which is what a deployment runs.
  * fer_dynrange is split into 15 delegate partitions, while most builds are
    delegated whole. The partition count is recorded next to every latency.
  * The undelegated reference path needs BUILTIN_WITHOUT_DEFAULT_DELEGATES.
    The script checks that it really is undelegated (no DELEGATE nodes, no
    XNNPACK line) and refuses the measurement otherwise.
  * Every configuration runs in a child process, so a delegate-prepare failure
    is captured with its stderr and reported rather than ending the run.

Measurement protocol
  - The CPU governor must be `performance`. Under `ondemand` the early
    iterations measure the frequency scaler, so the run is marked void.
    --allow-ondemand records a void run (pipeline checks only).
  - Raw per-iteration timings are kept, not only summaries.
  - Swap is sampled before and after; any growth voids the run.
  - Temperature and the firmware throttle word are recorded before and after
    every build, with a 60 s settle between builds.

Subcommands
  smoke     one build, few iterations: pipeline check
  sweep     all builds on the default (delegated) path
  threads   selected builds at --thread-list thread counts (default 1,2,4)
  baseline  undelegated reference path, few iterations (it can be ~1000x slower)

`threads` also runs on the x86 workstation, so the thread-count comparison
between the two machines uses the same code.

Output: artifacts/results/pi_01_<cmd>_r<NNN>.json (+ timestamped archive)
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pi_common as P

WARMUP_DEFAULT = 50
ITERS_DEFAULT = 500
SETTLE_DEFAULT = 60
SEED = 1234

# Delegate behaviour is version-specific: litert 2.1.6 delegates by default on
# x86 and 2.1.4 does not, so every latency figure is tied to this version.
LITERT_PIN = "2.1.4"

# subset used by the thread sweep: one float, the recommended format, one INT8
THREAD_SUBSET = ["fer_fp32", "fer_dynrange", "fer_int8_full_perchannel",
                 "ser_fp32", "ser_dynrange", "ser_int8_full_perchannel"]


# --------------------------------------------------------------------------
# child: one (model, mode, threads) configuration
# --------------------------------------------------------------------------
def measure(model_path: str, threads: int, mode: str, warmup: int, iters: int,
            max_seconds: float) -> dict:
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    out = {"model": Path(model_path).name, "threads": threads, "mode": mode,
           "warmup": warmup, "iters_requested": iters, "ok": False, "error": None}

    kw = {"model_path": model_path, "num_threads": threads}
    if mode == "reference":
        kw["experimental_op_resolver_type"] = \
            OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    elif mode == "requested":
        kw["experimental_default_delegate_latest_features"] = True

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

            set_t, invoke_t = interp.set_tensor, interp.invoke
            idx = inp["index"]

            for _ in range(warmup):
                set_t(idx, x); invoke_t()

            invoke_ms, total_ms = [], []
            t_budget = time.perf_counter() + max_seconds
            done = 0
            for _ in range(iters):
                t0 = time.perf_counter()
                set_t(idx, x)
                t1 = time.perf_counter()
                invoke_t()
                t2 = time.perf_counter()
                interp.get_tensor(od["index"])
                t3 = time.perf_counter()
                invoke_ms.append((t2 - t1) * 1000.0)
                total_ms.append((t3 - t0) * 1000.0)
                done += 1
                if time.perf_counter() > t_budget:
                    out["truncated_by_budget"] = True
                    break

            out.update({
                "ok": True,
                "iters_done": done,
                "invoke_ms_raw": invoke_ms,
                "total_ms_raw": total_ms,
                "invoke_ms": summarise(invoke_ms),
                "total_ms": summarise(total_ms),
                # The governor sample says whether the clock was controlled;
                # this says whether the machine was quiet. A median can hide
                # heavy contention. Diagnostic, never voiding: see
                # pi_common.contamination.
                "invoke_contamination": P.contamination(invoke_ms),
            })
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    err = box["text"]
    out["xnnpack_line_present"] = P.XNNPACK_LINE in err
    out["xnnpack_runtime_failure"] = "failed to create XNNPACK runtime" in err
    out["stderr"] = err.strip()[:2000]

    # hard gate: a "reference" run that delegated is not a baseline
    if mode == "reference" and out.get("ok"):
        if out.get("delegate_partitions") or out["xnnpack_line_present"]:
            out["ok"] = False
            out["error"] = ("BASELINE GATE FAILED: reference mode produced a "
                            f"delegate ({out.get('delegate_partitions')} partitions, "
                            f"line={out['xnnpack_line_present']})")
    return out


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


def run_child(model: Path, threads: int, mode: str, warmup: int, iters: int,
              max_seconds: float) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "child",
           "--model", str(model), "--threads", str(threads), "--mode", mode,
           "--warmup", str(warmup), "--iters", str(iters),
           "--max-seconds", str(max_seconds)]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=max_seconds + 600)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        # a delegate-prepare abort (see quant_12) lands here
        return {"model": model.name, "threads": threads, "mode": mode,
                "ok": False, "crashed": True, "returncode": proc.returncode,
                "xnnpack_runtime_failure":
                    "failed to create XNNPACK runtime" in proc.stderr,
                "error": "child produced no parsable result",
                "stderr": proc.stderr.strip()[-3000:]}


# --------------------------------------------------------------------------
def check_governor(args) -> tuple[str | None, bool | None, str]:
    """Gate on clock policy. Returns (governor, void, policy-label).

    `void=None` means refuse to run.

    Three states, not two. The Pi has a cpufreq governor and it must read
    `performance`. An x86 host running the thread sweep has no `scaling_governor`
    at all -- Windows exposes none -- and voiding that run would be wrong: the
    machine has no knob to have failed to set. But absence is also exactly what
    a Pi with unreadable sysfs looks like from here, and that Pi *should* stop.
    The two are indistinguishable in-process, so the operator asserts which
    machine this is with --allow-uncontrolled-clock, and the assertion is
    checked per config afterwards (see void_reasons).

    An uncontrolled clock is not a free pass, it is a declared limitation:
    turbo and thermal boost move an x86 clock during a run the way `ondemand`
    moves the Pi's. It is recorded in the result file as such so the x86
    figures are read with it attached.
    """
    gov = P.governor()
    if gov == "performance":
        return gov, False, "pinned:performance"

    if gov is None:
        if args.allow_uncontrolled_clock:
            return None, False, "uncontrolled:no cpufreq interface"
        print("\nNo cpufreq governor is readable on this machine.\n"
              "On the Pi that is a fault -- /sys/devices/system/cpu/cpu0/cpufreq/"
              "scaling_governor\nshould always answer, and a run that cannot "
              "confirm the clock is pinned is not\na timing. Fix the Pi.\n\n"
              "On a host that genuinely has no cpufreq interface (for example the "
              "x86 workstation),\npass --allow-uncontrolled-clock. The run is NOT marked "
              "void -- there is no\ngovernor to have failed to pin -- but the "
              "result records the clock as\nuncontrolled, and turbo/thermal "
              "boost is then a declared limitation of those\nnumbers.",
              file=sys.stderr)
        return None, None, "uncontrolled:no cpufreq interface"

    if args.allow_ondemand:
        return gov, True, f"unpinned:{gov}"
    print(f"\nCPU governor is `{gov}`, not `performance`.\n"
          "Under ondemand the first iterations of each batch measure the "
          "scaler's reaction\ntime, not the model. That is a VOID timing, not "
          "a slow one.\n\n"
          "  sudo cpufreq-set -g performance\n"
          "  echo performance | sudo tee "
          "/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor\n\n"
          "Re-run once pinned, or pass --allow-ondemand to record a run marked "
          "VOID.", file=sys.stderr)
    return gov, None, f"unpinned:{gov}"


def check_runtime() -> str:
    """Refuse to measure with a runtime that is absent or off-pin.

    If the sweep is launched under the wrong interpreter, every child fails on
    ModuleNotFoundError while the parent keeps sleeping through the settle
    periods, so the runtime is checked once, up front.

    The models are gated on integrity before measuring; the runtime doing the
    measuring gets the same treatment. This is a parent-side check on purpose:
    the child inherits sys.executable, so proving it here proves it there.
    """
    ver = P.litert_version()
    if ver is None:
        sys.exit(
            f"ai_edge_litert is not importable under {sys.executable}.\n"
            "The Pi scripts run from the pinned venv, not the system interpreter:\n"
            "  ~/research/.venv-pi/bin/python scripts/pi/pi_01_benchmark.py ...\n"
            "  (or: source ~/research/.venv-pi/bin/activate)\n"
            "On the x86 workstation, use a venv with ai-edge-litert 2.1.4.\n"
            "Refusing to measure.")
    if ver != LITERT_PIN:
        sys.exit(f"litert {ver} but the measurements are pinned to {LITERT_PIN}; "
                 f"delegate behaviour is version-specific. Refusing to measure.")
    return ver


def thread_list(args) -> list[int]:
    """The thread counts the `threads` sweep covers.

    Defaults to 1,2,4, since the Pi has four cores. The x86 workstation run adds
    8, so the cross-machine comparison covers the thread count used there.
    """
    try:
        ts = [int(t) for t in args.thread_list.split(",") if t.strip()]
    except ValueError:
        sys.exit(f"--thread-list must be comma-separated integers, got "
                 f"{args.thread_list!r}")
    if not ts or any(t < 1 for t in ts):
        sys.exit(f"--thread-list must be positive integers, got {args.thread_list!r}")
    return ts


def build_config_list(args, models) -> list[tuple]:
    by_name = {m.stem: m for m in models}
    if args.cmd == "smoke":
        m = by_name.get(args.model)
        if not m:
            sys.exit(f"unknown build {args.model}; have {sorted(by_name)}")
        return [(m, args.threads, args.mode)]
    if args.cmd == "sweep":
        return [(m, args.threads, args.mode) for m in models]
    if args.cmd == "threads":
        subset = [by_name[n] for n in THREAD_SUBSET if n in by_name]
        return [(m, t, args.mode) for m in subset for t in thread_list(args)]
    if args.cmd == "baseline":
        subset = [by_name[n] for n in (args.builds.split(",") if args.builds
                                       else THREAD_SUBSET) if n in by_name]
        return [(m, args.threads, "reference") for m in subset]
    raise SystemExit(f"unknown subcommand {args.cmd}")


def main(args) -> int:
    # Claimed before the runtime check, the integrity check or a single
    # iteration: a name collision found after a 40-minute sweep is one you
    # resolve by overwriting something. See pi_common.reserve_result.
    P.reserve_result(f"pi_01_{args.cmd}", args.run)
    prov = P.provenance_gate()

    check_runtime()

    models = [m for m in P.find_models() if m.parent == P.MODELS] or P.find_models()
    integrity = P.verify_models(models)
    bad = [r for r in integrity if r["status"] in ("EMPTY", "TRUNCATED", "MISMATCH")]
    if bad:
        sys.exit(f"model integrity failures, refusing to measure: "
                 f"{[r['name'] for r in bad]}")

    gov, void, clock_policy = check_governor(args)
    if void is None:
        return 3
    cpufreq = gov is not None

    configs = build_config_list(args, models)
    env_start = P.environment()
    swap_start = P.swap_used_mb()

    print(f"latency/{args.cmd}: {len(configs)} configs, warmup {args.warmup}, "
          f"iters {args.iters}, settle {args.settle}s, clock `{clock_policy}`"
          f"{'  [VOID]' if void else ''}")
    print(f"  run {args.run:03d} on {env_start['machine']} / "
          f"{env_start['cpu_model'] or env_start['board']}, "
          f"{env_start['cores']} cores, litert {env_start['litert']}")

    runs = []
    for i, (m, threads, mode) in enumerate(configs, 1):
        if i > 1 and args.settle:
            time.sleep(args.settle)
        pre_t, pre_swap = P.cpu_temp_c(), P.swap_used_mb()
        t0 = time.time()
        r = run_child(m, threads, mode, args.warmup, args.iters, args.max_seconds)
        r.update({
            "temp_c_before": pre_t, "temp_c_after": P.cpu_temp_c(),
            "swap_mb_before": pre_swap, "swap_mb_after": P.swap_used_mb(),
            "throttled_after": P.throttled(),
            "governor": P.governor(),
            "wall_seconds": round(time.time() - t0, 2),
            "model_bytes": m.stat().st_size,
        })
        r["void_reasons"] = void_reasons(r, void, gov, cpufreq)
        runs.append(r)

        lat = r.get("invoke_ms", {})
        flag = " VOID" if r["void_reasons"] else ""
        if r.get("ok"):
            temps = (f"  {r['temp_c_before']}→{r['temp_c_after']}°C"
                     if r["temp_c_before"] is not None else "")
            con = r.get("invoke_contamination") or {}
            # Only ever printed when it is not "quiet" -- a clean run should not
            # have to be read past, and a contaminated one must not be missable.
            noise = ("" if con.get("verdict") in (None, "quiet")
                     else f"  [{con['verdict'].upper()} p95/med={con['p95_over_median']}, "
                          f"{con['n_above']}/{con['n']} outliers]")
            print(f"  [{i}/{len(configs)}] {m.stem:<32} thr={threads} {mode:<9} "
                  f"median {lat.get('median'):>9.3f} ms  p95 {lat.get('p95'):>9.3f}  "
                  f"parts={r.get('delegate_partitions')}"
                  f"{temps}{flag}{noise}")
        else:
            print(f"  [{i}/{len(configs)}] {m.stem:<32} thr={threads} {mode:<9} "
                  f"FAILED: {str(r.get('error'))[:80]}{flag}")

    result = {
        "item": "latency", "script": "scripts/pi/pi_01_benchmark.py", "subcommand": args.cmd,
        "run": args.run,
        "parameters": {"warmup": args.warmup, "iters": args.iters,
                       "settle_seconds": args.settle, "mode": args.mode,
                       "seed": SEED, "max_seconds_per_config": args.max_seconds,
                       "thread_list": thread_list(args) if args.cmd == "threads"
                                      else None},
        "timing_note": ("invoke_ms times invoke() alone; total_ms adds set_tensor "
                        "and get_tensor. Input is random, fixed seed -- no op here "
                        "is data-dependent."),
        "environment_start": env_start, "environment_end": P.environment(),
        "provenance": prov,
        "swap_used_mb_start": swap_start, "swap_used_mb_end": P.swap_used_mb(),
        "governor_observed": gov,
        "clock_policy": clock_policy,
        "clock_note": (None if cpufreq else
                       "No cpufreq interface on this host, so the clock is not "
                       "pinned and turbo/thermal boost is uncontrolled. These "
                       "timings carry that as a declared limitation; they are "
                       "not void, because there is no governor to have failed "
                       "to set."),
        "void": bool(void) or any(r["void_reasons"] for r in runs),
        "model_integrity": integrity,
        "runs": runs,
    }
    path = P.save_result(f"pi_01_{args.cmd}", result, run=args.run)
    print(f"\n  wrote {path.relative_to(P.ROOT)}")
    if result["void"]:
        print("  RUN CONTAINS VOID CONFIGS -- do not cite these as timings",
              file=sys.stderr)
    crashed = [r for r in runs if not r.get("ok")]
    if crashed:
        print(f"  {len(crashed)} config(s) failed:", file=sys.stderr)
        for r in crashed:
            print(f"    {r['model']} thr={r['threads']} {r['mode']}: "
                  f"{str(r.get('error'))[:120]}", file=sys.stderr)
    return 0


def void_reasons(r: dict, void_gov: bool, gov: str, cpufreq: bool) -> list[str]:
    out = []
    if cpufreq:
        if void_gov or r.get("governor") != "performance":
            out.append(f"governor={r.get('governor')}")
    elif r.get("governor") is not None:
        # --allow-uncontrolled-clock asserted this machine has no cpufreq, and
        # a per-config sample just found one. The assertion was wrong, which
        # means this may be a Pi whose governor was never checked. Void it.
        out.append(f"cpufreq appeared mid-run (governor={r['governor']}); "
                   f"--allow-uncontrolled-clock was asserted falsely")
    if r.get("swap_mb_after") and r.get("swap_mb_before") is not None \
            and r["swap_mb_after"] > r["swap_mb_before"]:
        out.append(f"swap grew {r['swap_mb_before']}→{r['swap_mb_after']} MB")
    if r.get("throttled_after") not in (None, "0x0"):
        out.append(f"throttled={r['throttled_after']}")
    if r.get("truncated_by_budget"):
        out.append("truncated by time budget")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--run", type=int, required=True, help=(
            "run number. The result file name is built from it, and an "
            "already-used number is refused before the run starts."))
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--mode", default="default",
                       choices=["default", "requested", "reference"])
        p.add_argument("--warmup", type=int, default=WARMUP_DEFAULT)
        p.add_argument("--iters", type=int, default=ITERS_DEFAULT)
        p.add_argument("--settle", type=int, default=SETTLE_DEFAULT)
        p.add_argument("--max-seconds", type=float, default=900.0)
        p.add_argument("--allow-ondemand", action="store_true")
        p.add_argument("--allow-uncontrolled-clock", action="store_true", help=(
            "assert this host has no cpufreq governor to pin (for example the "
            "x86 workstation). Does not void the run; records the clock as uncontrolled. "
            "Voided per config if a governor turns up after all."))

    ps = sub.add_parser("smoke"); common(ps)
    ps.add_argument("--model", default="fer_dynrange")
    common(sub.add_parser("sweep"))
    pt = sub.add_parser("threads"); common(pt)
    pt.add_argument("--thread-list", default="1,2,4", help=(
        "comma-separated thread counts (default 1,2,4). The x86 workstation "
        "run adds 8."))
    pb = sub.add_parser("baseline"); common(pb)
    pb.add_argument("--builds", default=None)

    pc = sub.add_parser("child")
    pc.add_argument("--model", required=True)
    pc.add_argument("--threads", type=int, required=True)
    pc.add_argument("--mode", required=True)
    pc.add_argument("--warmup", type=int, required=True)
    pc.add_argument("--iters", type=int, required=True)
    pc.add_argument("--max-seconds", type=float, required=True)

    a = ap.parse_args()
    if a.cmd == "child":
        print(json.dumps(measure(a.model, a.threads, a.mode, a.warmup, a.iters,
                                 a.max_seconds)))
        sys.exit(0)
    sys.exit(main(a))
