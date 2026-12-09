$ErrorActionPreference = 'Stop'
$baselinePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $baselinePython)) { throw '项目 Python 环境不存在，请查看 README.md' }
$env:ADAPTIVE_FULL_DATA = Join-Path $PSScriptRoot 'full-validation-data'
& $baselinePython (Join-Path $PSScriptRoot 'evaluate_full_validation.py')
exit $LASTEXITCODE
