param([ValidateSet('run','resume')][string]$Mode = 'run')

$ErrorActionPreference = 'Stop'
$modelDir = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$workspaceDir = (Resolve-Path -LiteralPath (Join-Path $modelDir '..\..')).Path
$outputDir = Join-Path $modelDir 'optimize_v2_outputs'
$launcherDir = Join-Path $outputDir 'launcher'
New-Item -ItemType Directory -Path $launcherDir -Force | Out-Null
$launchTag = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$stdoutPath = Join-Path $launcherDir "$launchTag`_stdout.log"
$stderrPath = Join-Path $launcherDir "$launchTag`_stderr.log"
$pidPath = Join-Path $launcherDir 'pid.txt'

if (Test-Path -LiteralPath $pidPath) {
    $oldPid = [int](Get-Content -LiteralPath $pidPath -Raw)
    if (Get-Process -Id $oldPid -ErrorAction SilentlyContinue) {
        throw "M1 Stage8 launcher process $oldPid still exists; refusing a duplicate GPU job"
    }
}

$worker = Start-Process -FilePath 'wsl.exe' -ArgumentList @('bash', '06_DL/M1/run_m1_optimize_v2_wsl.sh', $Mode) `
    -WorkingDirectory $workspaceDir -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath -WindowStyle Hidden -PassThru
[System.IO.File]::WriteAllText($pidPath, [string]$worker.Id)
Write-Output "M1_STAGE8_LAUNCHED pid=$($worker.Id) mode=$Mode stdout=$stdoutPath stderr=$stderrPath"
