# 10-seed calibration sweep (quant_04) on the REFERENCE-kernel execution path.
# Slow: FER ~20-30 min/config, SER ~11 min/config. FER and SER run in parallel, about 20-30 hours.
# Safe to stop and re-run with -Resume: quant_04 resumes from its partial file.
# Keep the PC awake while it runs.
#
# Needs a Python with ai-edge-litert 2.1.4 (no default delegate). Newer litert (2.1.6)
# applies XNNPACK by default, so QUANT_XNNPACK=0 there still runs delegated: a 2026-11-27
# run on 2.1.6 produced 45/45 configs identical to the XNNPACK sweep. The check below
# refuses to start on the wrong version.
#
# Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File .\run\run_10seeds_reference.ps1 -Python C:\path\to\python310\python.exe
#   (add -Resume to continue an interrupted run)
param([switch]$Resume, [string]$Python = "")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py   = if ($Python) { $Python } else { Join-Path $root ".venv-ref\Scripts\python.exe" }
$lv = & $py -c "import importlib.metadata as m; print(m.version('ai-edge-litert'))"
if ($lv -ne "2.1.4") { throw "reference path needs ai-edge-litert 2.1.4 (no default delegate); $py has $lv" }
$res  = Join-Path $root "artifacts\results"
$fig  = Join-Path $root "artifacts\figures"
$out  = Join-Path $root "outputs\quant\calib10"
$logs = Join-Path $root "artifacts\logs"
$bak  = Join-Path $root "artifacts\backup_calib_before_reference"
New-Item -ItemType Directory -Force $out, $logs, $bak | Out-Null
Set-Location $root
if (-not $Resume) {
    foreach ($m in "fer","ser") {
        foreach ($f in "$res\quant_calibration_sensitivity_$m.json", "$fig\quant_calibration_$m.png") {
            if (Test-Path $f) { Copy-Item $f $bak -Force }
        }
    }
}
$env:QUANT_XNNPACK = "0"
$procs = @()
foreach ($m in "fer","ser") {
    $pyArgs = @("scripts\quant\quant_04_calibration_sensitivity.py","--model",$m,"--seeds","0","1","2","3","4","5","6","7","8","9")
    if (-not $Resume) { $pyArgs += "--restart" }
    $procs += Start-Process -FilePath $py -ArgumentList $pyArgs -WorkingDirectory $root -NoNewWindow -PassThru `
        -RedirectStandardOutput (Join-Path $logs "calib10_${m}_reference.log") `
        -RedirectStandardError  (Join-Path $logs "calib10_${m}_reference.err.log")
}
Write-Host "Running FER and SER reference sweeps in parallel... (logs in $logs)" -ForegroundColor Cyan
$procs | Wait-Process
foreach ($i in 0,1) {
    $m = @("fer","ser")[$i]
    if ($procs[$i].ExitCode -ne 0) { Write-Host "$m failed (exit $($procs[$i].ExitCode)); re-run with -Resume" -ForegroundColor Red; continue }
    Copy-Item "$res\quant_calibration_sensitivity_$m.json" (Join-Path $out "calib10_${m}_reference.json") -Force
    Copy-Item "$fig\quant_calibration_$m.png"              (Join-Path $out "calib10_${m}_reference.png")  -Force
    if (Test-Path "$bak\quant_calibration_sensitivity_$m.json") { Copy-Item "$bak\quant_calibration_sensitivity_$m.json" $res -Force }
    if (Test-Path "$bak\quant_calibration_$m.png")              { Copy-Item "$bak\quant_calibration_$m.png" $fig -Force }
}
Remove-Item Env:QUANT_XNNPACK -ErrorAction SilentlyContinue
Write-Host "DONE. Results in $out" -ForegroundColor Green
