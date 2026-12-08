<#
.SYNOPSIS
    Runs the sequential VOD front-half pipeline: add -> subs -> pick -> render -> status.
    Never runs approve or upload.py (human review gate).
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$Url,
    [switch]$UseApi
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $repoRoot "clipper")
try {
    $addOut = python clipper.py add $Url
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $addOut | Write-Host

    if ($addOut -match "^source\s+(\d+)") {
        $sid = $Matches[1]
    } else {
        throw "Could not parse source ID from: $addOut"
    }

    python clipper.py subs $sid
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($UseApi) {
        python clipper.py pick $sid --api
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        python clipper.py render
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        python clipper.py pick $sid
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Write-Host "Prompt files generated. Load picks with: python clipper.py pick $sid --load work\src$sid\picks1.json"
    }

    python clipper.py status
} finally {
    Pop-Location
}
