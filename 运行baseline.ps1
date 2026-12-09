$ErrorActionPreference = 'Stop'
$baselinePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $baselinePython)) { throw '项目 Python 环境不存在，请查看 README.md' }
& $baselinePython (Join-Path $PSScriptRoot 'evaluate_baseline.py') --device auto --batch-size 16 --steps 4
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $baselinePython (Join-Path $PSScriptRoot 'summarize_results.py')
exit $LASTEXITCODE
