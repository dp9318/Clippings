# Opt-in installer for Clippings Remotion transparent motion-graphics overlays.
# Keeps headless browser dependencies isolated from normal clipper runs.
$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$RemotionDir = Join-Path $RepoRoot "remotion"

if (-not (Test-Path $RemotionDir)) {
    throw "Remotion directory not found: $RemotionDir"
}

Write-Host "Installing Remotion dependencies in $RemotionDir ..." -ForegroundColor Cyan
Push-Location $RemotionDir
try {
    npm install
    npx remotion browser ensure
    Write-Host "`nRemotion setup complete. Enable it via config.json -> editing.overlay_engine = 'remotion' or --overlay-engine remotion." -ForegroundColor Green
} finally {
    Pop-Location
}
