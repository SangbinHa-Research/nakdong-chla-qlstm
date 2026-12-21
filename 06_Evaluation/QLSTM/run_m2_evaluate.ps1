param(
    [ValidateSet('run','check','checks','authorize','audit','dependencies')][string]$Mode = 'run',
    [switch]$Background
)
$ErrorActionPreference = 'Stop'
$evaluateScript = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run_m2_evaluate_wsl.sh')).Path
if ($evaluateScript -notmatch '^([A-Za-z]):\\(.*)$') { throw "Unsupported path: $evaluateScript" }
$evaluateWsl = '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\', '/')
if ($Background) {
    if ($Mode -ne 'run') { throw 'Background is for run only' }
    $evaluateLogDir = Join-Path $PSScriptRoot 'evaluation_outputs/launcher'
    New-Item -ItemType Directory -Path $evaluateLogDir -Force | Out-Null
    $evaluateStamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
    $evaluateStdout = Join-Path $evaluateLogDir ($evaluateStamp + '_stdout.log')
    $evaluateStderr = Join-Path $evaluateLogDir ($evaluateStamp + '_stderr.log')
    $evaluateProcess = Start-Process -FilePath 'wsl.exe' -ArgumentList @('-d','Ubuntu','--','bash',('"' + $evaluateWsl + '"'),$Mode) -WindowStyle Hidden -PassThru -RedirectStandardOutput $evaluateStdout -RedirectStandardError $evaluateStderr
    [pscustomobject]@{pid=$evaluateProcess.Id;mode=$Mode;stdout=$evaluateStdout;stderr=$evaluateStderr;started_utc=$evaluateStamp} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evaluateLogDir 'latest.json') -Encoding UTF8
    Write-Output "M2_STAGE12_LAUNCHED pid=$($evaluateProcess.Id) stdout=$evaluateStdout stderr=$evaluateStderr"
} else {
    & wsl.exe -d Ubuntu -- bash $evaluateWsl $Mode
    exit $LASTEXITCODE
}
