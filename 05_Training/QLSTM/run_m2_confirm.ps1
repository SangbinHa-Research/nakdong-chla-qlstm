param(
    [ValidateSet('run','resume','status','stop','prepare','checks')][string]$Mode = 'run',
    [switch]$Background
)
$ErrorActionPreference = 'Stop'
$confirmScript = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'run_m2_confirm_wsl.sh')).Path
if ($confirmScript -notmatch '^([A-Za-z]):\\(.*)$') { throw "Unsupported path: $confirmScript" }
$confirmWsl = '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + ($Matches[2] -replace '\\', '/')
if ($Background) {
    if ($Mode -notin @('run','resume')) { throw 'Background is for run/resume only' }
    $confirmLogDir = Join-Path $PSScriptRoot 'confirm_outputs/launcher'
    New-Item -ItemType Directory -Path $confirmLogDir -Force | Out-Null
    $confirmStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $confirmStdout = Join-Path $confirmLogDir ($confirmStamp + '_stdout.log')
    $confirmStderr = Join-Path $confirmLogDir ($confirmStamp + '_stderr.log')
    $confirmProcess = Start-Process -FilePath 'wsl.exe' -ArgumentList @('-d','Ubuntu','--','bash',('"' + $confirmWsl + '"'),$Mode) -WindowStyle Hidden -PassThru -RedirectStandardOutput $confirmStdout -RedirectStandardError $confirmStderr
    [pscustomobject]@{pid=$confirmProcess.Id;mode=$Mode;stdout=$confirmStdout;stderr=$confirmStderr;started=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $confirmLogDir ($confirmStamp + '_launch.json')) -Encoding UTF8
    Write-Output "Started WSL PID=$($confirmProcess.Id) stdout=$confirmStdout stderr=$confirmStderr"
} else {
    & wsl.exe -d Ubuntu -- bash $confirmWsl $Mode
    exit $LASTEXITCODE
}

