<#
.SYNOPSIS
    Installs core Windows dependencies via winget, verifies FFmpeg filters/encoders,
    installs YouTube upload Python packages, and runs clipper offline self-tests.
#>
$ErrorActionPreference = "Stop"

$packages = @(
    "Python.Python.3.12",
    "yt-dlp.yt-dlp",
    "DenoLand.Deno",
    "Gyan.FFmpeg"
)

foreach ($pkg in $packages) {
    Write-Host "Installing/checking $pkg..."
    winget install --id $pkg -e --accept-source-agreements --accept-package-agreements
}

Write-Host "Verifying FFmpeg libass and libx264..."
$filters = ffmpeg -filters 2>$null | Select-String " ass "
$encoders = ffmpeg -encoders 2>$null | Select-String " libx264 "
if (-not $filters) { throw "FFmpeg 'ass' (libass) filter not found." }
if (-not $encoders) { throw "FFmpeg 'libx264' encoder not found." }

Write-Host "Installing YouTube upload dependencies..."
python -m pip install --upgrade google-api-python-client google-auth-oauthlib

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $repoRoot "clipper")
try {
    python test_clipper.py
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
