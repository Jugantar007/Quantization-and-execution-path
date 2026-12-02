# Running the Raspberry Pi experiments

Hardware: Raspberry Pi 4 Model B (2 GB RAM, Rev 1.5), Debian 13, Python 3.13.
The scripts are in `scripts/pi/` and need only `ai-edge-litert` and numpy.

## Setup

Clone the repository on the Pi (not on a network mount: git is very slow there):

```bash
git clone <this repository> ~/research
cd ~/research
python3 -m venv ~/research/.venv-pi        # Debian marks the system Python as externally managed
~/research/.venv-pi/bin/pip install -r requirements/pi.txt
source ~/research/.venv-pi/bin/activate
```

`ai-edge-litert` is pinned to 2.1.4 because delegate behaviour is version-specific, and
every latency figure is tied to the runtime version. The scripts refuse to run on another
version.

### Models

The `.tflite` builds are produced on the workstation in `artifacts/models/`, which is not
tracked. Copy all 21 of them to `~/research/artifacts/models/` on the Pi. Every script
checks each file against `outputs/quant/quant_conversion_manifest.json` (size and SHA-256)
before using it, and refuses truncated or mismatched files. Builds not in the manifest
(fine-tuned and QAT) are only checked for being non-empty.

### CPU governor

The Pi defaults to `ondemand`, which changes the clock during a run. Pin it before any
timing run:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor     # should print: performance
```

Every script records the governor it observed; a timing run under `ondemand` is marked void.

## Run order

Every measuring script takes `--run <N>`, a run number that goes into the result file name
(`artifacts/results/<name>_r<NNN>.json`), so no run can overwrite another.

```bash
python scripts/pi/pi_00_verify.py --run 1               # delegate check; must pass first
python scripts/pi/pi_01_benchmark.py sweep --run 2      # latency, all 21 builds, 4 threads
python scripts/pi/pi_01_benchmark.py threads --run 3    # thread sweep (1, 2, 4 threads)
python scripts/pi/pi_02_memory.py memory --run 4        # peak memory per build
python scripts/pi/pi_03_throughput.py throughput --run 5
python scripts/pi/pi_04_thermal.py thermal --run 6      # 900 s soak + cooldown
python scripts/pi/pi_05_parity.py --run 7               # accuracy parity with the workstation
python scripts/pi/pi_06_dynrange_parity_diag.py --run 8
python scripts/pi/pi_audit_envelopes.py --run 9         # read-only provenance audit
```

Parity for the facial model needs `outputs/FER/fer_test_set.npz`, built on the workstation
with `scripts/quant/quant_13_stage_fer_test.py build` (and checked with `verify`), then
copied to the Pi.

## Thread sweep on the x86 workstation

The same script runs on the workstation so the cross-machine comparison uses identical
code and timing:

```powershell
python scripts\pi\pi_01_benchmark.py threads --run <N> --thread-list 1,2,4,8 --allow-uncontrolled-clock
python scripts\pi\pi_01_compare.py --run <N> --x86 <x86 result> --pi <Pi result>
```

Use a Python environment with `ai-edge-litert` 2.1.4. `--allow-uncontrolled-clock` is needed
because Windows exposes no CPU governor; it records the clock as uncontrolled instead of
voiding the run. Never pass it on the Pi.

## Measurement rules the scripts enforce

- Raw per-iteration timings are stored, not only summaries.
- Swap is sampled before and after; any growth voids a timing run.
- Temperature and the firmware throttle word (`vcgencmd get_throttled`) are recorded before
  and after every build. Both the "now" and the "since boot" bits are decoded: the standard
  frequency interface can report full clock speed while the firmware is capping it.
- Nothing else should run on the Pi during a timing run, including monitoring from another
  terminal.
- Result files record the git commit and whether the working tree was modified. The commit
  hashes in the committed results refer to the original working repository.
