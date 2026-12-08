<#
.SYNOPSIS
  Stops AI Studio and frees the memory held by Docker: stops the containers, quits Docker Desktop and shuts
  down the WSL2 virtual machine (the "VmmemWSL" process). Database data is kept.

.EXAMPLE
  .\stop.ps1              # stop the project, Docker Desktop and WSL (VmmemWSL disappears)
  .\stop.ps1 -Down        # also remove the containers (data volumes are still kept)
  .\stop.ps1 -KeepDocker  # only stop the project's containers
  .\stop.ps1 -KeepWsl     # quit Docker Desktop but leave your other WSL distributions running
#>
[CmdletBinding()]
param(
    [switch]$Down,
    [switch]$KeepDocker,
    [switch]$KeepWsl
)

Set-Location -Path $PSScriptRoot
$Project = 'ai-studio'   # must match "name:" in docker-compose.yml

function Step($msg) { Write-Host ""; Write-Host "==> $msg" -ForegroundColor Cyan }
function Info($msg) { Write-Host "    $msg" }
function Warn($msg) { Write-Host "    [!] $msg" -ForegroundColor Yellow }

# 1. Containers ---------------------------------------------------------------------------------------------
Step "Stopping the AI Studio containers"
$dockerUp = $false
if (Get-Command docker -ErrorAction SilentlyContinue) {
    docker info *> $null
    $dockerUp = ($LASTEXITCODE -eq 0)
}
if ($dockerUp) {
    if ($Down) { docker compose -p $Project down } else { docker compose -p $Project stop }
    if ($LASTEXITCODE -ne 0) { Warn "docker compose returned $LASTEXITCODE." } else { Info "Containers stopped (data kept)." }
} else {
    Info "Docker is not running: nothing to stop."
}
if ($KeepDocker) { Write-Host ""; Write-Host "Done (Docker Desktop left running)." -ForegroundColor Green; exit 0 }

# 2. Docker Desktop -----------------------------------------------------------------------------------------
Step "Quitting Docker Desktop"
$quit = $false
if ($dockerUp) {
    docker desktop stop *> $null              # Docker Desktop 4.37+: clean shutdown
    $quit = ($LASTEXITCODE -eq 0)
}
if (-not $quit) {
    $names = 'Docker Desktop', 'com.docker.backend', 'com.docker.build', 'com.docker.dev-envs', 'docker-sandbox'
    $procs = Get-Process -Name $names -ErrorAction SilentlyContinue
    if ($procs) { $procs | Stop-Process -Force -ErrorAction SilentlyContinue; Start-Sleep -Seconds 2 }
}
Info "Docker Desktop closed."

# 3. WSL2 virtual machine (VmmemWSL) ------------------------------------------------------------------------
if ($KeepWsl) {
    Step "Stopping only Docker's WSL distributions"
    foreach ($d in 'docker-desktop', 'docker-desktop-data') { wsl --terminate $d *> $null }
    Warn "VmmemWSL keeps running while other WSL distributions are active."
} else {
    Step "Shutting down WSL (frees VmmemWSL)"
    wsl --shutdown
    Start-Sleep -Seconds 2
    if (Get-Process -Name 'VmmemWSL', 'vmmem' -ErrorAction SilentlyContinue) { Warn "VmmemWSL is still there: wait a few seconds, it closes on its own." }
    else { Info "VmmemWSL stopped." }
}

Write-Host ""
Write-Host "AI Studio stopped. Start it again with .\setup.ps1 (or open Docker Desktop, then docker compose up -d)." -ForegroundColor Green
