# 10-seed calibration sweep (quant_04) on the XNNPACK (delegated) execution path.
# About 2 hours on an RTX 4060 workstation: FER ~1-4.5 min/config x 60, SER ~15-60 s/config x 60.
# Resumes from artifacts\results\quant_calibration_partial_<model>.json if it exists;
# quant_04 refuses to resume a partial file written on the other execution path.
# Keep the PC awake while it runs, and do not click inside the window (QuickEdit pauses it).
#
# Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File .\run\run_10seeds_xnnpack.ps1
#   powershell -ExecutionPolicy Bypass -File .\run\run_10seeds_xnnpack.ps1 -Python C:\path\to\python.exe
param([string]$Python = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py   = if ($Python) { $Python } else { Join-Path $root ".venv-qat\Scripts\python.exe" }
$res  = Join-Path $root "artifacts\results"
$fig  = Join-Path $root "artifacts\figures"
$out  = Join-Path $root "outputs\quant\calib10"
$logs = Join-Path $root "artifacts\logs"
$bak  = Join-Path $root "artifacts\backup_calib_before_xnnpack"
New-Item -ItemType Directory -Force $out, $logs, $bak | Out-Null
Set-Location $root

foreach ($m in "fer","ser") {
    if (Test-Path (Join-Path $out "calib10_${m}_xnnpack.json")) { Write-Host "$m already done, skipping"; continue }
    # quant_04 overwrites these; keep the existing ones safe and restore them afterwards
    foreach ($f in "$res\quant_calibration_sensitivity_$m.json", "$fig\quant_calibration_$m.png") {
        if (Test-Path $f) { Copy-Item $f $bak -Force }
    }
    $env:QUANT_XNNPACK = "1"
    Write-Host "=== $m : XNNPACK, seeds 0-9 ===" -ForegroundColor Cyan
    $ErrorActionPreference = "Continue"   # TensorFlow writes warnings to stderr; don't treat them as errors
    & $py "scripts\quant\quant_04_calibration_sensitivity.py" --model $m --seeds 0 1 2 3 4 5 6 7 8 9 *>&1 |
        Tee-Object -FilePath (Join-Path $logs "calib10_${m}_xnnpack.log") -Append
    $code = $LASTEXITCODE
    $ErrorActionPreference = "Stop"
    if ($code -ne 0) { throw "quant_04 failed for $m (exit $code); re-run this script to resume" }
    Copy-Item "$res\quant_calibration_sensitivity_$m.json" (Join-Path $out "calib10_${m}_xnnpack.json") -Force
    Copy-Item "$fig\quant_calibration_$m.png"              (Join-Path $out "calib10_${m}_xnnpack.png")  -Force
    foreach ($f in "quant_calibration_sensitivity_$m.json") { if (Test-Path "$bak\$f") { Copy-Item "$bak\$f" $res -Force } }
    foreach ($f in "quant_calibration_$m.png")              { if (Test-Path "$bak\$f") { Copy-Item "$bak\$f" $fig -Force } }
}
Remove-Item Env:QUANT_XNNPACK -ErrorAction SilentlyContinue
Write-Host "DONE. Results in $out" -ForegroundColor Green
