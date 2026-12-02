"""
pi_00  Verify the XNNPACK delegate on the Raspberry Pi before measuring anything.

On x86, ai-edge-litert 2.1.4 creates no delegate unless asked, so quantized
graphs fall back to TFLite's reference kernels. Delegate kernel coverage is
architecture-specific, so this has to be checked on the Pi itself.

For each model and thread count, three construction modes are probed:
    default    plain construction: whatever the platform does unasked
    requested  experimental_default_delegate_latest_features=True
    reference  BUILTIN_WITHOUT_DEFAULT_DELEGATES: delegate suppressed

For `requested`, the delegate must be real: at least one DELEGATE node in the
allocated plan and one invoke() returning finite output. For `reference`, there
must be no XNNPACK line and no DELEGATE node. What `default` does is recorded as
a platform property (on aarch64 it delegates).

Each probe runs in a child process, so a delegate-prepare abort is recorded as
a failed probe instead of ending the run.

Output: artifacts/results/pi_00_verify.json
Exit:   0 passed, 1 failed, 2 nothing to verify
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pi_common as P

THREAD_COUNTS = [1, 4]  # 4 = deployment; 1 = the low-thread case quant_12 needs
MODES = ["default", "requested", "reference"]


# --------------------------------------------------------------------------
# child probe -- one interpreter construction, reported as JSON on stdout
# --------------------------------------------------------------------------
def probe(model_path: str, threads: int, mode: str) -> dict:
    """One interpreter construction in one of three modes.

    default    plain construction -- whatever this platform does unasked
    requested  experimental_default_delegate_latest_features=True
    reference  BUILTIN_WITHOUT_DEFAULT_DELEGATES -- delegate suppressed

    `reference` exists because on aarch64 the delegate is applied by default,
    so not asking for it does not give a reference-kernel baseline here. The
    two-path latency comparison needs a path that is genuinely undelegated.
    """
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    out = {"model": Path(model_path).name, "threads": threads, "mode": mode,
           "delegate_requested": mode == "requested", "ok": False, "error": None}

    kw = {"model_path": model_path, "num_threads": threads}
    if mode == "requested":
        kw["experimental_default_delegate_latest_features"] = True
    elif mode == "reference":
        kw["experimental_op_resolver_type"] = \
            OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES

    with P.capture_stderr() as box:
        try:
            interp = Interpreter(**kw)
            interp.allocate_tensors()
            details = interp._get_ops_details()
            inp = interp.get_input_details()[0]
            od = interp.get_output_details()[0]

            # one real invoke: prepare succeeding is not the same as running
            shape = [d if d > 0 else 1 for d in inp["shape"]]
            if inp["dtype"] in (np.int8, np.uint8):
                lo, hi = (-128, 128) if inp["dtype"] == np.int8 else (0, 256)
                x = np.random.randint(lo, hi, size=shape).astype(inp["dtype"])
            else:
                x = np.random.rand(*shape).astype(inp["dtype"])
            interp.set_tensor(inp["index"], x)
            interp.invoke()
            y = interp.get_tensor(od["index"])

            parts = [d for d in details if d["op_name"] == "DELEGATE"]
            out.update({
                "ok": True,
                "plan_nodes": len(details),
                "delegate_partitions": len(parts),
                "delegate_node_indices": [int(d["index"]) for d in parts],
                "input_dtype": np.dtype(inp["dtype"]).name,
                "output_dtype": np.dtype(od["dtype"]).name,
                "output_finite": bool(np.isfinite(y.astype(np.float64)).all()),
            })
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    stderr = box["text"]
    out["xnnpack_line_present"] = P.XNNPACK_LINE in stderr
    out["stderr"] = stderr.strip()[:2000]
    return out


def run_probe_child(model_path: str, threads: int, mode: str) -> dict:
    """Probe in a child so a delegate-prepare abort is data, not a lost run."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--probe", model_path,
           "--threads", str(threads), "--mode", mode]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"model": Path(model_path).name, "threads": threads, "mode": mode,
                "delegate_requested": mode == "requested", "ok": False,
                "crashed": True, "returncode": proc.returncode,
                "xnnpack_line_present": P.XNNPACK_LINE in proc.stderr,
                "error": "child produced no parsable result",
                "stderr": proc.stderr.strip()[-2000:]}


# --------------------------------------------------------------------------
def main(args) -> int:
    # Claim the run number first, so a collision with an existing result file
    # is caught before the probe sweep instead of after it.
    P.reserve_result("pi_00_verify", args.run)
    PROV = P.provenance_gate()

    models = P.find_models()
    if not models:
        print("no .tflite models reachable -- copy the builds to artifacts/models/ or outputs/quant/", file=sys.stderr)
        return 2

    env_start = P.environment()
    swap_start = P.swap_used_mb()

    integrity = P.verify_models(models)
    bad = [r for r in integrity if r["status"] in ("EMPTY", "TRUNCATED", "MISMATCH")]
    if bad:
        print("model integrity failures -- do not probe these:", file=sys.stderr)
        for r in bad:
            print(f"  {r['name']:<30} {r['status']:<10} {r['bytes']} bytes"
                  f" (expected {r.get('expected_bytes', '?')})", file=sys.stderr)
        models = [m for m in models
                  if m.name not in {r["name"] for r in bad}]
        if not models:
            P.save_result("pi_00_verify", {
                "item": "delegate_check", "script": "scripts/pi/pi_00_verify.py", "run": args.run,
                "environment_start": env_start, "model_integrity": integrity,
                "gate": {"passed": False,
                         "reason": "no model survived the manifest integrity check"}},
                run=args.run)
            return 2

    probes = []
    for m in models:
        for t in THREAD_COUNTS:
            for mode in MODES:
                r = run_probe_child(str(m), t, mode)
                r["model_bytes"] = m.stat().st_size
                r["model_source"] = ("outputs/quant" if m.parent == P.COMMITTED_MODELS
                                     else "artifacts/models")
                probes.append(r)

    default_path = [p for p in probes if p["mode"] == "default"]
    delegated = [p for p in probes if p["mode"] == "requested"]
    reference = [p for p in probes if p["mode"] == "reference"]
    loadable = [p for p in probes if p.get("ok")]

    # What the default path does is a property of the platform, not a pass
    # criterion: on x86 litert 2.1.4 applies no delegate unless asked, while on
    # aarch64 the same version delegates by default. What the latency runs need
    # is an execution path that is known, consistent and delegated; a silent
    # per-format fallback is the problem, not delegation itself.
    default_delegates = [bool(p.get("delegate_partitions")) for p in default_path
                         if p.get("ok")]
    default_behaviour = ("delegates" if all(default_delegates) and default_delegates
                         else "no_delegate" if not any(default_delegates)
                         else "INCONSISTENT")

    # when asked, a delegate that is announced, present in the plan, and runs
    delegated_ok = [p for p in delegated
                    if p.get("ok") and p.get("xnnpack_line_present")
                    and p.get("delegate_partitions", 0) > 0
                    and p.get("output_finite")]
    delegated_all = bool(delegated) and len(delegated_ok) == len(delegated)

    # no model may load but sit on reference kernels once the delegate is asked for
    no_silent_fallback = default_behaviour != "INCONSISTENT"
    all_models_load = len(loadable) == len(probes)

    # an undelegated baseline must remain reachable, or the two paths cannot be compared
    reference_ok = [p for p in reference
                    if p.get("ok") and not p.get("delegate_partitions")
                    and not p.get("xnnpack_line_present")]
    reference_clean = bool(reference) and len(reference_ok) == len(reference)

    passed = (delegated_all and no_silent_fallback and all_models_load
              and reference_clean)

    env_end = P.environment()
    result = {
        "item": "delegate_check",
        "script": "scripts/pi/pi_00_verify.py",
        "run": args.run,
        "question": ("on x86, litert 2.1.4 delegates nothing unless asked; does "
                     "that hold on aarch64, and can this Pi reach the delegated "
                     "path at all?"),
        "environment_start": env_start,
        "provenance": PROV,
        "environment_end": env_end,
        "swap_used_mb_start": swap_start,
        "swap_used_mb_end": P.swap_used_mb(),
        "xnnpack_line_watched_for": P.XNNPACK_LINE,
        "thread_counts": THREAD_COUNTS,
        "models_found": [{"name": m.name, "bytes": m.stat().st_size,
                          "source": ("outputs/quant" if m.parent == P.COMMITTED_MODELS
                                     else "artifacts/models")} for m in models],
        "model_integrity": integrity,
        "models_excluded_by_integrity": [r["name"] for r in bad],
        "probes": probes,
        "platform_default_path": default_behaviour,
        "x86_default_path": "no_delegate",
        "differs_from_x86_default": default_behaviour == "delegates",
        "gate": {
            "criteria": {
                "every_model_loads": all_models_load,
                "delegated_path_works_everywhere": delegated_all,
                "default_path_consistent_across_models": no_silent_fallback,
            },
            "delegated_probes_ok": f"{len(delegated_ok)}/{len(delegated)}",
            "reference_probes_clean": f"{len(reference_ok)}/{len(reference)}",
            "models_loaded": f"{len(loadable)}/{len(probes)}",
            "superseded_criterion": ("an earlier version also required the default "
                                     "path to apply no delegate; that is x86 behaviour "
                                     "and is recorded as a finding, not a criterion"),
            "passed": passed,
        },
        "caveat": ("governor is not `performance`; this check measures no time, so "
                   "it is not void, but the timing scripts must pin it first."
                   if env_start["governor"] != "performance" else None),
    }
    path = P.save_result("pi_00_verify", result, run=args.run)

    # ---------------------------------------------------------------- report
    print(f"\nXNNPACK delegate verification")
    print(f"  board     {env_start['board']}")
    print(f"  litert    {env_start['litert']}   python {env_start['python']}   "
          f"numpy {env_start['numpy']}")
    print(f"  governor  {env_start['governor']}   temp {env_start['temp_c']} °C   "
          f"throttled {env_start['throttled']}")
    print(f"  models    {len(models)} reachable\n")

    hdr = (f"  {'model':<32} {'thr':>3} {'mode':>9} {'line':>5} {'parts':>5} "
           f"{'nodes':>6}  status")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for p in probes:
        status = "ok" if p.get("ok") else (p.get("error") or "crashed")
        print(f"  {p['model']:<32} {p['threads']:>3} {p['mode']:>9} "
              f"{'yes' if p.get('xnnpack_line_present') else 'no':>5} "
              f"{p.get('delegate_partitions', '-'):>5} {p.get('plan_nodes', '-'):>6}  "
              f"{status[:60]}")

    print(f"\n  every model loads .................. {len(loadable)}/{len(probes)}")
    print(f"  delegated path works ............... {len(delegated_ok)}/{len(delegated)}")
    print(f"  undelegated baseline reachable ..... {len(reference_ok)}/{len(reference)}")
    print(f"  default path on this platform ...... {default_behaviour}"
          f"  (x86 workstation: no_delegate)")
    print(f"\n  Delegate check {'PASSED' if passed else 'FAILED'} -- {path.relative_to(P.ROOT)}")
    if not passed:
        print("\n  Do not run the timing scripts. A failed delegate check means every "
              "subsequent\n  measurement would run on reference kernels.", file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", metavar="MODEL")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mode", choices=MODES, default="default")
    ap.add_argument("--run", type=int, help=(
        "run number. Required: the result file name is built from it, so "
        "a later run cannot overwrite an earlier one."))
    a = ap.parse_args()
    if a.probe:
        print(json.dumps(probe(a.probe, a.threads, a.mode)))
        sys.exit(0)
    if a.run is None:
        ap.error("--run is required (the run number used in the result file name)")
    sys.exit(main(a))
