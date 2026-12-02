#!/usr/bin/env python3
"""Cross-machine latency comparison from two `threads` result files.

Measures nothing. Reads one result file from the Raspberry Pi and one from the
x86 workstation and recomputes, from the raw per-iteration timings
(`invoke_ms_raw`), the medians, ratios and p-values reported for the thread
sweep. The stored `invoke_ms` summaries are used only as a cross-check.

scipy is not installed on the Pi, so the Mann-Whitney U test is implemented
here: exact ranks with tie correction and a normal approximation with continuity
correction, which is what scipy uses by default at n = 500 per side.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import pi_common as C

SUBSET_SER = ("ser_dynrange", "ser_int8_full_perchannel")


# ------------------------------------------------------------------ statistics
def mannwhitney_u(a, b) -> dict:
    """Two-sided Mann-Whitney U. Ranks are exact; the p-value is the normal
    approximation with tie correction and a continuity correction.

    Used instead of a t-test because latency distributions are not normal: they
    have a hard floor and a long upper tail (compare any `max` with its `p99`).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])

    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(allv), dtype=float)
    tie_term = 0.0
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        t = j - i + 1
        if t > 1:
            tie_term += t ** 3 - t
        i = j + 1

    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    u = min(u1, n1 * n2 - u1)
    mu = n1 * n2 / 2.0
    n = n1 + n2
    sigma2 = (n1 * n2 / 12.0) * ((n + 1) - tie_term / (n * (n - 1)))
    if sigma2 <= 0:
        return {"u": u1, "z": None, "p": None, "n1": n1, "n2": n2,
                "note": "zero variance -- all values tied"}
    z = (u - mu + 0.5) / math.sqrt(sigma2)
    p = min(1.0, 2.0 * 0.5 * math.erfc(abs(z) / math.sqrt(2)))
    return {"u": float(u1), "z": float(z), "p": float(p), "n1": n1, "n2": n2,
            "ties_corrected": tie_term > 0}


# ------------------------------------------------------------------- loading
def load(path: Path) -> dict:
    doc = json.loads(Path(path).read_text())
    doc["_path"] = str(path)
    return doc


def index(doc: dict) -> dict:
    return {(r["model"].replace(".tflite", ""), r["threads"]): r
            for r in doc["runs"]}


def check_file(doc: dict, expect_mode: str | None) -> dict:
    """Structural audit of a result file. Independent of what it measured."""
    problems = []
    configs = doc["runs"]
    for r in configs:
        tag = f'{r["model"]}@{r["threads"]}'
        raw = r.get("invoke_ms_raw") or []
        if not r.get("ok"):
            problems.append(f"{tag}: ok=False ({r.get('error')})")
        if r.get("iters_done") != r.get("iters_requested"):
            problems.append(f"{tag}: {r.get('iters_done')}/{r.get('iters_requested')} iters")
        if len(raw) != r.get("iters_done"):
            problems.append(f"{tag}: raw array {len(raw)} != iters_done {r.get('iters_done')}")
        if r.get("void_reasons"):
            problems.append(f"{tag}: void_reasons={r['void_reasons']}")
        if not r.get("xnnpack_line_present"):
            problems.append(f"{tag}: no XNNPACK line")
        if r.get("xnnpack_runtime_failure"):
            problems.append(f"{tag}: xnnpack_runtime_failure")
        if not r.get("delegate_partitions"):
            problems.append(f"{tag}: delegate_partitions={r.get('delegate_partitions')}")
        if expect_mode and r.get("mode") != expect_mode:
            problems.append(f"{tag}: mode={r.get('mode')} expected {expect_mode}")
    return {
        "path": doc["_path"],
        "run": doc.get("run"),
        "configs": len(configs),
        "file_void": doc.get("void"),
        "clock_policy": doc.get("clock_policy"),
        "governor_observed": doc.get("governor_observed"),
        "git_sha_start": doc.get("environment_start", {}).get("git_sha"),
        "git_sha_end": doc.get("environment_end", {}).get("git_sha"),
        "git_dirty_start": doc.get("environment_start", {}).get("git_dirty"),
        "machine": doc.get("environment_start", {}).get("machine"),
        "litert": doc.get("environment_start", {}).get("litert"),
        "mode": doc.get("parameters", {}).get("mode"),
        "iters": doc.get("parameters", {}).get("iters"),
        "problems": problems,
        "clean": not problems,
    }


def recompute_medians(doc: dict) -> dict:
    """Recompute every median from the raw array and diff against the stored one.

    A stored summary that disagrees with its own raw array would mean the
    summary was computed over something other than what was saved.
    """
    out, worst = [], 0.0
    for (m, t), r in sorted(index(doc).items()):
        raw = np.asarray(r["invoke_ms_raw"], dtype=float)
        rec = float(np.median(raw))
        stored = r["invoke_ms"]["median"]
        d = abs(rec - stored)
        worst = max(worst, d)
        out.append({"model": m, "threads": t, "stored_median_ms": stored,
                    "recomputed_median_ms": round(rec, 6),
                    "abs_diff_ms": d, "n_raw": len(raw)})
    return {"per_config": out, "worst_abs_diff_ms": worst,
            "tolerance_ms": 5e-4,
            "agrees": worst <= 5e-4,
            "note": "tolerance is one half of the stored summary's 4-dp rounding"}


def ser_contest(doc: dict, threads: list[int]) -> list[dict]:
    """dynrange vs full-INT8 on SER, per thread count, from raw arrays."""
    idx = index(doc)
    rows = []
    for t in threads:
        if (SUBSET_SER[0], t) not in idx or (SUBSET_SER[1], t) not in idx:
            continue
        dr = np.asarray(idx[(SUBSET_SER[0], t)]["invoke_ms_raw"], dtype=float)
        i8 = np.asarray(idx[(SUBSET_SER[1], t)]["invoke_ms_raw"], dtype=float)
        mdr, mi8 = float(np.median(dr)), float(np.median(i8))
        test = mannwhitney_u(dr, i8)
        rows.append({
            "threads": t,
            "ser_dynrange_median_ms": round(mdr, 4),
            "ser_int8_full_perchannel_median_ms": round(mi8, 4),
            "winner": "ser_dynrange" if mdr < mi8 else "ser_int8_full_perchannel",
            "ratio_slower_over_faster": round(max(mdr, mi8) / min(mdr, mi8), 4),
            "mannwhitney": test,
        })
    return rows


def integrity_cross_check(a: dict, b: dict) -> dict:
    """Are the two machines running byte-identical models?

    Neither result file asserts this -- each verifies its own copy against the
    manifest. A matched comparison needs the two copies matched to each other,
    and the eleven `unlisted` builds have no manifest SHA to be matched by.
    """
    ai = {e["name"]: e for e in a.get("model_integrity", [])}
    bi = {e["name"]: e for e in b.get("model_integrity", [])}
    shared = sorted(set(ai) & set(bi))
    by_sha, by_bytes, mismatched = [], [], []
    for n in shared:
        x, y = ai[n], bi[n]
        sx, sy = x.get("sha256_16"), y.get("sha256_16")
        if sx and sy:
            (by_sha if (sx == sy and x["bytes"] == y["bytes"]) else mismatched).append(n)
        elif x.get("bytes") == y.get("bytes"):
            by_bytes.append(n)
        else:
            mismatched.append(n)
    return {
        "models_in_both": len(shared),
        "only_in_a": sorted(set(ai) - set(bi)),
        "only_in_b": sorted(set(bi) - set(ai)),
        "identical_by_sha256_prefix": by_sha,
        "identical_by_size_only": by_bytes,
        "mismatched": mismatched,
        "all_match": not mismatched,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=int, required=True, help="run-log number")
    ap.add_argument("--x86", default="outputs/pi/pi_01_threads_r022_x86.json")
    ap.add_argument("--pi", default="outputs/pi/pi_01_threads.json")
    ap.add_argument("--name", default="pi_01_compare")
    args = ap.parse_args()

    C.reserve_result(args.name, args.run)
    prov = C.provenance_gate()

    x86 = load(C.ROOT / args.x86)
    pi = load(C.ROOT / args.pi)

    x86_threads = sorted({r["threads"] for r in x86["runs"]})
    pi_threads = sorted({r["threads"] for r in pi["runs"]})
    matched = sorted(set(x86_threads) & set(pi_threads))

    payload = {
        "item": "latency_compare",
        "script": "scripts/pi/pi_01_compare.py",
        "subcommand": "compare",
        "run": args.run,
        "analysis_only": True,
        "note": ("Recomputation and cross-machine comparison of two existing result "
                 "files. Takes no timing, loads no model, and is not a measurement -- "
                 "governor and thermal state are irrelevant to it and are recorded "
                 "only because the envelope is fixed."),
        "inputs": {"x86": str(args.x86), "pi": str(args.pi)},
        "environment_start": C.environment(),
        "provenance": prov,
        "file_checks": {
            "x86": check_file(x86, expect_mode="requested"),
            "pi": check_file(pi, expect_mode=None),
        },
        "median_recomputation": {
            "x86": recompute_medians(x86),
            "pi": recompute_medians(pi),
        },
        "thread_counts": {"x86": x86_threads, "pi": pi_threads, "matched": matched},
        "ser_contest": {
            "x86": ser_contest(x86, x86_threads),
            "pi": ser_contest(pi, pi_threads),
        },
        "model_integrity_cross_check": integrity_cross_check(x86, pi),
    }
    payload["environment_end"] = C.environment()

    path = C.save_result(args.name, payload, args.run)

    # ------------------------------------------------------------ report
    print(f"wrote {path}")
    for side in ("x86", "pi"):
        fc = payload["file_checks"][side]
        print(f"\n[{side}] {fc['path']}")
        print(f"   machine={fc['machine']} litert={fc['litert']} mode={fc['mode']} "
              f"iters={fc['iters']} configs={fc['configs']}")
        print(f"   file_void={fc['file_void']} clock_policy={fc['clock_policy']}")
        print(f"   git_sha={fc['git_sha_start']} dirty={fc['git_dirty_start']}")
        print(f"   structural problems: {len(fc['problems'])}")
        for p in fc["problems"]:
            print(f"      - {p}")
        mr = payload["median_recomputation"][side]
        print(f"   medians recomputed from raw: agrees={mr['agrees']} "
              f"(worst {mr['worst_abs_diff_ms']:.2e} ms over {len(mr['per_config'])} configs)")

    ic = payload["model_integrity_cross_check"]
    print(f"\n[models] {ic['models_in_both']} in both; "
          f"{len(ic['identical_by_sha256_prefix'])} identical by SHA-256 prefix, "
          f"{len(ic['identical_by_size_only'])} by size only, "
          f"{len(ic['mismatched'])} mismatched")

    for side in ("x86", "pi"):
        print(f"\n[SER dynrange vs full-INT8 -- {side}]")
        for row in payload["ser_contest"][side]:
            mw = row["mannwhitney"]
            p = mw["p"]
            print(f"   thr={row['threads']}: dynrange={row['ser_dynrange_median_ms']:9.4f} "
                  f"int8={row['ser_int8_full_perchannel_median_ms']:9.4f}  "
                  f"winner={row['winner']:26s} {row['ratio_slower_over_faster']:.3f}x  "
                  f"p={p:.3e}" if p is not None else "   (degenerate)")


if __name__ == "__main__":
    main()
