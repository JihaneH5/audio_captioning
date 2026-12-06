# Run one sequence at a time. All completed observations are resumed.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv/Scripts/python.exe'
& $python -u ablation_study/scripts/run_all.py
if ($LASTEXITCODE -ne 0) { throw 'Study execution failed. Inspect the saved outputs before resuming.' }
