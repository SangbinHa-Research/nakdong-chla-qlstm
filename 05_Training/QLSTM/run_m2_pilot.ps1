param([string]$Suite = '')
$ErrorActionPreference = 'Stop'
$pilotScript = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run_m2_pilot_wsl.sh')).Path
function Convert-PilotPath([string]$Value) {
    if ($Value -notmatch '^([A-Za-z]):\\(.*)$') { throw "Unsupported Windows path: $Value" }
    return '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\', '/')
}
$pilotWslScript = Convert-PilotPath $pilotScript
if ($Suite) {
    $pilotResolvedSuite = (Resolve-Path -LiteralPath $Suite).Path
    & wsl.exe -d Ubuntu -- bash $pilotWslScript --suite (Convert-PilotPath $pilotResolvedSuite)
} else {
    & wsl.exe -d Ubuntu -- bash $pilotWslScript
}
exit $LASTEXITCODE

