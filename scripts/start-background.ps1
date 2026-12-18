param([ValidateSet('server','watcher')][string]$Service = 'server')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runsPath = Join-Path $projectRoot 'runs'
New-Item -ItemType Directory -Path $runsPath -Force | Out-Null
$pidPath = Join-Path $runsPath ($Service + '.pid')
if (Test-Path -LiteralPath $pidPath) {
    $prior = Get-Content -LiteralPath $pidPath | ConvertFrom-Json
    $process = Get-Process -Id $prior.pid -ErrorAction SilentlyContinue
    if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $prior.startTicks) { Write-Output "$Service already running"; exit 0 }
}
$pythonPath = $env:POP_OUTLINE_PYTHON
if (-not $pythonPath) { $pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $pythonPath)) { $pythonPath = Join-Path (Split-Path -Parent $projectRoot) 'kigenocr\.venv\Scripts\python.exe' }
$scriptName = if ($Service -eq 'server') { 'serve.py' } else { 'watch.py' }
$scriptPath = Join-Path $PSScriptRoot $scriptName
$env:PYTHONIOENCODING = 'utf-8'
$started = Start-Process -FilePath $pythonPath -ArgumentList @('-u', ('"' + $scriptPath + '"')) -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runsPath ($Service + '.log')) -RedirectStandardError (Join-Path $runsPath ($Service + '-error.log'))
@{ pid = $started.Id; startTicks = $started.StartTime.ToUniversalTime().Ticks.ToString() } | ConvertTo-Json | Set-Content -LiteralPath $pidPath
Write-Output "Object-outline $Service started"
