# Start the full stack for local development (Windows PowerShell).
#   ML service (gRPC :50051) -> Rust API (:8080) -> Vite dev server (:5173)
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\dev.ps1 [-NoFrontend] [-Release]
param(
    [switch]$NoFrontend,
    [switch]$Release
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Logs = Join-Path $Root "artifacts\logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null

function Wait-Port([int]$Port, [int]$TimeoutSec = 120) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $ok = Test-NetConnection -ComputerName 127.0.0.1 -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue
        if ($ok) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

Write-Host "[1/3] ML service (gRPC :50051)  log: artifacts\logs\ml.log"
$ml = Start-Process -PassThru -NoNewWindow -FilePath "python" -ArgumentList "-m", "chess_ml.rpc.server" `
    -WorkingDirectory (Join-Path $Root "ml") -RedirectStandardOutput "$Logs\ml.log" -RedirectStandardError "$Logs\ml.err.log"
if (-not (Wait-Port 50051)) { Write-Warning "ML service did not open :50051 (the API will run in degraded mode)" }

Write-Host "[2/3] Rust API (:8080)  log: artifacts\logs\server.log"
$cargoArgs = @("run", "-p", "api-server", "--bin", "chess-server")
if ($Release) { $cargoArgs = @("run", "--release", "-p", "api-server", "--bin", "chess-server") }
$server = Start-Process -PassThru -NoNewWindow -FilePath "cargo" -ArgumentList $cargoArgs `
    -WorkingDirectory (Join-Path $Root "backend") -RedirectStandardOutput "$Logs\server.log" -RedirectStandardError "$Logs\server.err.log"
if (-not (Wait-Port 8080 600)) { Write-Warning "API did not open :8080 - check artifacts\logs\server.err.log" }

$web = $null
if (-not $NoFrontend) {
    Write-Host "[3/3] Frontend (http://127.0.0.1:5173)"
    $web = Start-Process -PassThru -NoNewWindow -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory (Join-Path $Root "frontend")
}

Write-Host "`nRunning. Press Ctrl+C to stop all services."
try {
    while ($true) { Start-Sleep -Seconds 1 }
} finally {
    foreach ($p in @($web, $server, $ml)) {
        if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    }
}
