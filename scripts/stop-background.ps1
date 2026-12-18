param([ValidateSet('server','watcher')][string]$Service = 'server')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pidPath = Join-Path $projectRoot ('runs\' + $Service + '.pid')
if (-not (Test-Path -LiteralPath $pidPath)) { Write-Output "$Service is not running"; exit 0 }
$record = Get-Content -LiteralPath $pidPath | ConvertFrom-Json
$process = Get-Process -Id $record.pid -ErrorAction SilentlyContinue
if ($process -and $process.StartTime.ToUniversalTime().Ticks.ToString() -eq $record.startTicks) { Stop-Process -Id $record.pid }
Remove-Item -LiteralPath $pidPath
Write-Output "Object-outline $Service stopped"
