# Automated verification & ML accuracy benchmark runner for AlphaSense (Windows PowerShell)
$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

& $python (Join-Path $PSScriptRoot "run_all_checks.py")
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
