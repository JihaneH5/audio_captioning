# Run from the repository root. Existing completed observations are resumed.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $repo
$python = Join-Path $repo '.venv/Scripts/python.exe'
function Run-StudyStep([string[]] $Arguments) {
    & $python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Study step failed: $($Arguments -join ' ')" }
}
if (-not (Test-Path 'ablation_study/frozen_config.json')) {
    Run-StudyStep @('-u','ablation_study/scripts/run_study.py','--pilot')
    Run-StudyStep @('ablation_study/scripts/validate_pilot.py')
    Run-StudyStep @('-u','ablation_study/scripts/run_study.py','--split','tuning','--freeze')
}
Run-StudyStep @('-u','ablation_study/scripts/run_study.py','--split','test')
Run-StudyStep @('ablation_study/scripts/analyze.py')
Run-StudyStep @('ablation_study/scripts/report.py')
Run-StudyStep @('ablation_study/scripts/execute_notebook.py')
$nodeRoot = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/node'
$node = Join-Path $nodeRoot 'bin/node.exe'
if (Test-Path $node) {
    New-Item -ItemType Directory -Force ablation_study/cache/artifact | Out-Null
    if (-not (Test-Path ablation_study/cache/artifact/node_modules)) {
        New-Item -ItemType Junction -Path ablation_study/cache/artifact/node_modules -Target (Join-Path $nodeRoot 'node_modules') | Out-Null
    }
    Copy-Item ablation_study/scripts/export_workbook.mjs ablation_study/cache/artifact/export_workbook.mjs
    & $node ablation_study/cache/artifact/export_workbook.mjs ablation_study/results/analysis
    if ($LASTEXITCODE -ne 0) { throw 'Workbook export failed' }
} else {
    Write-Warning 'Codex bundled Artifact Tool unavailable: CSV, figures, report and notebook are complete; XLSX must be exported in the documented environment.'
}
Write-Output 'Study execution and analysis completed. Review status.json and human-verification requirements before publication.'
