#!/usr/bin/env python3
"""Read-only audit: does every result file record the code version that produced it?

Checks the environment block of every result file for a git SHA and a
working-tree status. It writes its own result file and changes nothing else.

Two envelope formats are checked:
  Pi scripts           `environment_start` / `environment_end` -> `git_sha`, `git_dirty`
  workstation scripts  `_environment`                          -> no git field

States reported
  PRESENT       a non-null SHA is recorded
  NULL          the field exists but is null (the probe ran and failed)
  FIELD-ABSENT  an environment block exists but has no SHA field
  NO-ENVELOPE   no environment block at all

A file with a SHA and `git_dirty: true` is counted separately, since its SHA does
not describe the exact code that ran.

Note: the SHAs refer to the original working repository, not to this one.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pi_common as C

PATTERNS = ("outputs/**/*.json", "artifacts/results/**/*.json")


def probe(doc) -> list[dict]:
    """Every place a git SHA could legitimately live in this repo's conventions."""
    found = []
    if not isinstance(doc, dict):
        return found
    for where in ("environment_start", "environment_end"):
        env = doc.get(where)
        if isinstance(env, dict):
            found.append({
                "where": where,
                "state": "PRESENT" if env.get("git_sha") else "NULL",
                "git_sha": env.get("git_sha"),
                "git_dirty": env.get("git_dirty"),
            } if "git_sha" in env else {
                "where": where, "state": "FIELD-ABSENT",
                "git_sha": None, "git_dirty": None})
    env = doc.get("_environment")
    if isinstance(env, dict):
        found.append({
            "where": "_environment",
            "state": "PRESENT" if env.get("git_sha") else
                     ("NULL" if "git_sha" in env else "FIELD-ABSENT"),
            "git_sha": env.get("git_sha"),
            "git_dirty": env.get("git_dirty"),
        })
    if "git_sha" in doc:
        found.append({
            "where": "top-level",
            "state": "PRESENT" if doc.get("git_sha") else "NULL",
            "git_sha": doc.get("git_sha"),
            "git_dirty": doc.get("git_dirty"),
        })
    return found


def verdict(hits: list[dict]) -> str:
    if not hits:
        return "NO-ENVELOPE"
    states = {h["state"] for h in hits}
    if states == {"PRESENT"}:
        return "PRESENT"
    if "PRESENT" in states:
        return "PARTIAL"
    if "NULL" in states:
        return "NULL"
    return "FIELD-ABSENT"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=int, required=True, help="run-log number")
    ap.add_argument("--name", default="pi_audit_envelopes")
    args = ap.parse_args()

    C.reserve_result(args.name, args.run)
    prov = C.provenance_gate()

    files = sorted({p for pat in PATTERNS for p in C.ROOT.glob(pat)})
    rows = []
    for f in files:
        rel = str(f.relative_to(C.ROOT))
        try:
            doc = json.loads(f.read_text())
        except Exception as ex:
            rows.append({"file": rel, "verdict": "UNPARSEABLE",
                         "error": str(ex)[:120], "hits": []})
            continue
        hits = probe(doc)
        v = verdict(hits)
        shas = {h["git_sha"] for h in hits if h["git_sha"]}
        dirty = any(h["git_dirty"] is True for h in hits)
        rows.append({
            "file": rel,
            "group": "B" if rel.startswith(("outputs/pi/", "artifacts/results/")) else "A",
            "verdict": v,
            "sha": sorted(shas),
            "sha_stable_start_to_end": len(shas) <= 1,
            "dirty": dirty,
            "traceable": v == "PRESENT" and not dirty and len(shas) == 1,
            "hits": hits,
        })

    def count(pred):
        return sum(1 for r in rows if pred(r))

    summary = {
        "files_audited": len(rows),
        "by_verdict": {v: count(lambda r, v=v: r["verdict"] == v)
                       for v in sorted({r["verdict"] for r in rows})},
        "group_b": {
            "files": count(lambda r: r.get("group") == "B"),
            "sha_present": count(lambda r: r.get("group") == "B" and r["verdict"] == "PRESENT"),
            "sha_null": count(lambda r: r.get("group") == "B" and r["verdict"] == "NULL"),
            "present_but_dirty": count(lambda r: r.get("group") == "B"
                                       and r["verdict"] == "PRESENT" and r["dirty"]),
            "traceable": count(lambda r: r.get("group") == "B" and r.get("traceable")),
        },
        "group_a": {
            "files": count(lambda r: r.get("group") == "A"),
            "sha_present": count(lambda r: r.get("group") == "A" and r["verdict"] == "PRESENT"),
            "field_absent": count(lambda r: r.get("group") == "A" and r["verdict"] == "FIELD-ABSENT"),
            "no_envelope": count(lambda r: r.get("group") == "A" and r["verdict"] == "NO-ENVELOPE"),
        },
        "sha_changed_mid_run": [r["file"] for r in rows if not r.get("sha_stable_start_to_end", True)],
    }

    payload = {
        "item": "audit",
        "script": "scripts/pi/pi_audit_envelopes.py",
        "run": args.run,
        "read_only": True,
        "analysis_only": True,
        "question": ("one result file was found with git_sha null. Do other result files "
                     "carry the same gap silently?"),
        "patterns": list(PATTERNS),
        "environment_start": C.environment(),
        "provenance": prov,
        "summary": summary,
        "rows": rows,
    }
    payload["environment_end"] = C.environment()
    path = C.save_result(args.name, payload, args.run)

    print(f"wrote {path}\n")
    print(f"{'VERDICT':<14} {'DIRTY':<6} {'FILE':<54} SHA")
    print("-" * 100)
    for r in sorted(rows, key=lambda r: (r.get("group", "Z"), r["verdict"], r["file"])):
        print(f"{r['verdict']:<14} {('yes' if r.get('dirty') else '-'):<6} "
              f"{r['file'][:53]:<54} {','.join(r.get('sha') or []) or '-'}")
    print()
    print("SUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
