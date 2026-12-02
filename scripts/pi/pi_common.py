"""Shared helpers for the Raspberry Pi scripts.

Separate from src/common.py, which imports matplotlib, sklearn and config.py.
The Pi runtime environment is ai-edge-litert 2.1.4 and numpy only, so that every
package version recorded with a latency number is known.

Provides the result envelope written by every Pi script and readers for the
board state that can affect a measurement: CPU governor, temperature, the
firmware throttle word, and swap.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import platform
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (this file is in scripts/pi/)
RESULTS = ROOT / "artifacts" / "results"
MODELS = ROOT / "artifacts" / "models"
COMMITTED_MODELS = ROOT / "outputs" / "quant"

XNNPACK_LINE = "Created TensorFlow Lite XNNPACK delegate for CPU."


# ---------------------------------------------------------------- shell probes
def _run(cmd) -> str | None:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def _read(path) -> str | None:
    try:
        return Path(path).read_text().strip()
    except Exception:
        return None


def cpu_temp_c() -> float | None:
    """Package temperature. Reported on every run."""
    raw = _read("/sys/class/thermal/thermal_zone0/temp")
    return round(int(raw) / 1000.0, 1) if raw and raw.isdigit() else None


def governor() -> str | None:
    """`ondemand` changes clock mid-run. A timing taken under it is void."""
    return _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")


def cpu_mhz() -> dict:
    cur = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    mx = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    return {"current_mhz": int(cur) // 1000 if cur else None,
            "max_mhz": int(mx) // 1000 if mx else None}


def throttled() -> str | None:
    """vcgencmd's throttle word. Non-zero bits invalidate a timing run."""
    out = _run("vcgencmd get_throttled")
    return out.split("=")[-1] if out and "=" in out else out


def meminfo_mb() -> dict:
    txt = _read("/proc/meminfo") or ""
    def kb(key):
        m = re.search(rf"^{key}:\s+(\d+) kB", txt, re.M)
        return int(m.group(1)) // 1024 if m else None
    return {"total_mb": kb("MemTotal"), "available_mb": kb("MemAvailable"),
            "swap_total_mb": kb("SwapTotal"), "swap_free_mb": kb("SwapFree")}


def swap_used_mb() -> int | None:
    """Sampled before and after every run. Swapping makes a run void."""
    m = meminfo_mb()
    if m["swap_total_mb"] is None or m["swap_free_mb"] is None:
        return None
    return m["swap_total_mb"] - m["swap_free_mb"]


def board_model() -> str | None:
    v = _read("/proc/device-tree/model")
    return v.replace("\x00", "").strip() if v else None


def cpu_model() -> str | None:
    """Which CPU this actually is.

    The probes above return `None` off a Pi. The thread sweep also runs on an
    x86 workstation, and a cross-machine result file must name both CPUs.
    """
    m = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo") or "", re.M)
    if m:
        return m.group(1).strip()
    m = re.search(r"^Model\s*:\s*(.+)$", _read("/proc/cpuinfo") or "", re.M)
    return m.group(1).strip() if m else (platform.processor() or None)


def os_pretty_name() -> str | None:
    m = re.search(r'^PRETTY_NAME="(.*)"', _read("/etc/os-release") or "", re.M)
    return m.group(1) if m else None


def git_sha() -> str | None:
    return _run(f'git -C "{ROOT}" rev-parse --short HEAD')


def git_dirty() -> bool | None:
    # ROOT is quoted so that checkout paths containing spaces work; unquoted,
    # the shell splits the path and every git probe silently returns None.
    out = _run(f'git -C "{ROOT}" status --porcelain')
    return None if out is None and not _run(f'git -C "{ROOT}" rev-parse HEAD') \
        else bool(out)


_PORCELAIN = re.compile(r"^\s*([A-Z?!]{1,2})\s+(.*)$")


def git_dirty_paths() -> list[str] | None:
    """Which paths are dirty, not merely whether any are. See provenance_gate.

    Parsed with a regex rather than a fixed `line[3:]` offset, because `_run`
    strips its output and that removes the leading space from `git status
    --porcelain`'s *first* line only -- ` M pi/x.py` becomes `M pi/x.py`, one
    character short, so a fixed offset eats a character of the path and only
    ever on the first entry. Found when the gate's own first run reported
    `i/pi_00_verify.py` and classified it as non-code because it no longer
    started with `pi/`.

    A helper that silently corrupts the provenance it collects is worse than
    one that fails, so this is handled here rather than at the call site.
    """
    out = _run(f'git -C "{ROOT}" status --porcelain')
    if out is None:
        # `_run` returns None for empty output as well as for failure, so a
        # CLEAN tree and a broken git are the same value here. They must not be:
        # reporting "no dirty paths" for a repo we cannot read would hand the
        # gate a false clean bill of health and mark an untraceable run
        # `traceable: true`. Disambiguate the way git_dirty() already does --
        # if git answers at all, empty means clean; if it does not, say unknown.
        return [] if _run(f'git -C "{ROOT}" rev-parse HEAD') else None
    paths = []
    for line in out.splitlines():
        m = _PORCELAIN.match(line)
        if not m:
            continue
        p = m.group(2).strip().strip('"')
        paths.append(p.split(" -> ")[-1] if " -> " in p else p)
    return paths


# Uncommitted changes under these paths make a measurement untraceable;
# changes elsewhere (documentation, notes) do not.
CODE_PREFIXES = ("scripts/", "src/")
CODE_FILES = ()


def provenance_gate(strict: bool = True) -> dict:
    """Refuse to measure when the result envelope cannot identify the code.

    Fatal when there is no git SHA: a result whose envelope cannot name the code
    that produced it cannot be traced.

    Loud but not fatal when the working tree is dirty, because what matters is
    which files are modified. Uncommitted documentation cannot change what a
    script measured; uncommitted code can. The gate separates the two, warns on
    modified code, and records both lists in the envelope.
    """
    sha = git_sha()
    paths = git_dirty_paths()

    if sha is None:
        sys.exit(
            "\nPROVENANCE GATE FAILED: git_sha is None.\n\n"
            "The result envelope cannot identify the code that produced it, so "
            "any number\nthis run writes is untraceable.\n\n"
            f"ROOT is {ROOT!r}. If that path contains a space, check that "
            "git_sha() quotes it.\nIf this is not a git checkout, it is not a "
            "place to take a measurement from.\n\n"
            "Refusing to measure.")

    if paths is None:
        dirty_code, dirty_other, dirty = [], [], None
    else:
        dirty_code = sorted(p for p in paths
                            if p.startswith(CODE_PREFIXES) or p in CODE_FILES)
        dirty_other = sorted(p for p in paths if p not in dirty_code)
        dirty = bool(paths)

    if dirty_code:
        print("\n" + "!" * 72, file=sys.stderr)
        print("PROVENANCE WARNING: measuring with uncommitted changes to CODE.",
              file=sys.stderr)
        for p in dirty_code:
            print(f"    {p}", file=sys.stderr)
        print(f"\nThe envelope will record git_sha {sha}, and that SHA does NOT "
              f"describe\nwhat is about to run. This is not fatal -- see "
              f"pi_common.provenance_gate --\nbut the result file is only "
              f"honest if its run notes say so.\n"
              f"Commit first unless you have a reason not to.", file=sys.stderr)
        print("!" * 72 + "\n", file=sys.stderr)
    elif dirty_other:
        print(f"  provenance: {sha}, tree dirty but only outside code "
              f"({len(dirty_other)} path(s), e.g. {dirty_other[0]}) -- "
              f"measurement is traceable")
    else:
        print(f"  provenance: {sha}, tree clean")

    return {
        "git_sha": sha,
        "git_dirty": dirty,
        "dirty_code_paths": dirty_code,
        "dirty_other_paths": dirty_other,
        "code_dirty": bool(dirty_code),
        "traceable": bool(sha) and not dirty_code,
        "gate": "fatal on missing sha; warn on dirty code; ignore dirty prose",
        "code_scope": {"prefixes": list(CODE_PREFIXES), "files": list(CODE_FILES)},
    }


def _version(mod: str) -> str | None:
    try:
        return __import__(mod).__version__
    except Exception:
        return None


def litert_version() -> str | None:
    """Quoted next to every latency figure -- README.md:104 requires it."""
    return _version("ai_edge_litert")


# ---------------------------------------------------------------- environment
def environment() -> dict:
    """The fixed envelope written into every Raspberry Pi result file."""
    return {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "board": board_model(),
        "cpu_model": cpu_model(),
        "os": os_pretty_name(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cores": os.cpu_count(),
        "python": sys.version.split()[0],
        "litert": litert_version(),
        "numpy": _version("numpy"),
        "governor": governor(),
        "clock": cpu_mhz(),
        "memory": meminfo_mb(),
        "throttled": throttled(),
        "temp_c": cpu_temp_c(),
    }


# ------------------------------------------------------- stderr fd capture
@contextmanager
def capture_stderr():
    """Capture stderr at the file-descriptor level.

    The XNNPACK line is emitted by TFLite's C++ layer straight to fd 2, so
    `contextlib.redirect_stderr` (which only rebinds sys.stderr) never sees it.
    Nothing here sets TF_CPP_MIN_LOG_LEVEL: the quant_* scripts set it to "3",
    which suppresses exactly the line the delegate check looks for.
    """
    import tempfile
    saved = os.dup(2)
    tmp = tempfile.TemporaryFile(mode="w+b")
    box = {"text": ""}
    try:
        sys.stderr.flush()
        os.dup2(tmp.fileno(), 2)
        yield box
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        tmp.seek(0)
        box["text"] = tmp.read().decode("utf-8", "replace")
        tmp.close()


# ---------------------------------------------------------------- result file
def result_path(name: str, run: int) -> Path:
    """The one filename a given run may write. Canonical, and per-run unique."""
    return RESULTS / f"{name}_r{int(run):03d}.json"


def reserve_result(name: str, run: int) -> Path:
    """Refuse a run number that has already written a file -- BEFORE measuring.

    Called at startup, not at save time. A collision discovered after a
    40-minute sweep is a collision you resolve by overwriting something, which
    is how this failure keeps happening.
    """
    p = result_path(name, run)
    if p.exists():
        raise SystemExit(
            f"{p.name} already exists -- run {run:03d} has already written a "
            f"result.\nThe run log is append-only and so is its evidence: a "
            f"re-run is a new\nrun number, not the same number written twice. "
            f"Pass the next --run.")
    return p


def save_result(name: str, payload: dict, run: int) -> Path:
    """Save a result file before anything is printed.

    The file name carries the run number (`<name>_r<NNN>.json`), so a later run
    can never overwrite an earlier one. A timestamped archive copy is written
    as well.
    """
    RESULTS.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, indent=2, default=str)

    # Microsecond timestamp plus an explicit collision check: two saves within
    # the same second must not overwrite each other's archive.
    stamp = _dt.datetime.now().strftime("%Y%m%dT%H%M%S_%f")
    archive = RESULTS / f"{name}_r{int(run):03d}_{stamp}.json"
    n = 0
    while archive.exists():
        n += 1
        archive = RESULTS / f"{name}_r{int(run):03d}_{stamp}-{n}.json"
    archive.write_text(blob)

    path = result_path(name, run)
    path.write_text(blob)
    return path


# ------------------------------------------------- per-iteration distribution
# Thresholds were set from two existing runs:
#
#   Pi, governor pinned, quiet board        -> p95/median <= 1.05 on all 18
#                                              configs, 0/500 iterations above
#                                              1.5x median on every one
#   x86, no governor, busy workstation      -> p95/median up to 4.06, and
#                                              160/500 above 1.5x median on
#                                              fer_fp32 at 2 threads
#
# The gap between those is wide, so a threshold anywhere inside it separates them.
CONTAM_FACTOR = 1.5          # an iteration this far above its own median is an outlier
CONTAM_CLEAN_P95 = 1.10      # p95/median at or below this is quiet
CONTAM_CLEAN_FRAC = 0.01     # and at most this fraction of iterations are outliers
CONTAM_SUSPECT_P95 = 1.50
CONTAM_SUSPECT_FRAC = 0.05


def contamination(values: list[float], factor: float = CONTAM_FACTOR) -> dict:
    """Is this per-iteration distribution quiet, or was something else running?

    A median can hide contention completely: on a busy workstation fer_fp32 at
    2 threads had an ordinary-looking median but a p95 four times larger. Only
    the shape of the tail shows it, so it is measured on every configuration.

    This complements the governor check: that one asks whether the clock was
    controlled, this one asks whether the machine was quiet.

    Deliberately non-fatal. 1% contamination is clearly fine and 32% clearly is
    not, but there is no evidence for a voiding threshold in between, so the
    statistic and a verdict are recorded and the reader decides.
    """
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    p95 = s[min(n - 1, int(round(0.95 * (n - 1))))]
    n_above = sum(1 for v in s if v > factor * med)
    frac = n_above / n
    ratio = (p95 / med) if med else None

    if ratio is not None and ratio <= CONTAM_CLEAN_P95 and frac <= CONTAM_CLEAN_FRAC:
        verdict = "quiet"
    elif ratio is not None and ratio <= CONTAM_SUSPECT_P95 and frac <= CONTAM_SUSPECT_FRAC:
        verdict = "suspect"
    else:
        verdict = "contaminated"

    return {
        "n": n,
        "median": round(med, 4),
        "p95": round(p95, 4),
        "p95_over_median": round(ratio, 4) if ratio is not None else None,
        "outlier_factor": factor,
        "n_above": n_above,
        "frac_above": round(frac, 5),
        "verdict": verdict,
        "fatal": False,
        "note": ("Diagnostic, never voiding -- see docstring. Thresholds set "
                 "from a quiet Pi run and a contended x86 run."),
    }


MANIFEST = ROOT / "outputs" / "quant" / "quant_conversion_manifest.json"


def verify_models(paths) -> list[dict]:
    """Check each .tflite against the workstation's conversion manifest.

    An interrupted copy once left 0-byte model files whose only symptom was
    `Mmap of '5' at offset '0' failed with error '22'` from inside the runtime,
    so size and SHA-256 are checked before any model is trusted.

    Builds outside the manifest (the fine-tuned and QAT ones, committed under
    outputs/quant/) have no expected hash; they are reported `unlisted` and are
    checked only for being non-empty.
    """
    import hashlib
    expected = {}
    try:
        man = json.loads(MANIFEST.read_text())
        for tag, m in man.get("models", {}).items():
            for fmt, d in m.get("tflite", {}).items():
                expected[f"{tag}_{fmt}.tflite"] = d
    except Exception:
        pass

    out = []
    for p in paths:
        size = p.stat().st_size
        rec = {"name": p.name, "bytes": size, "empty": size == 0}
        exp = expected.get(p.name)
        if exp is None:
            rec["status"] = "unlisted" if size else "EMPTY"
        else:
            sha16 = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            rec["sha256_16"] = sha16
            rec["expected_bytes"] = exp.get("bytes")
            rec["expected_sha256_16"] = exp.get("sha256_16")
            rec["status"] = ("ok" if sha16 == exp.get("sha256_16")
                             and size == exp.get("bytes")
                             else "EMPTY" if size == 0
                             else "TRUNCATED" if size < exp.get("bytes", 0)
                             else "MISMATCH")
        out.append(rec)
    return out


def find_models() -> list[Path]:
    """Every .tflite reachable on this Pi, scratch area first.

    `artifacts/models/` is gitignored and populated from the CIFS mount;
    `outputs/quant/` carries the few builds committed to the repo. Both are
    listed so the delegate check can run whether or not the mount is up.
    """
    seen, out = set(), []
    for d in (MODELS, COMMITTED_MODELS):
        for p in sorted(d.glob("*.tflite")) if d.exists() else []:
            if p.name not in seen:
                seen.add(p.name)
                out.append(p)
    return out
