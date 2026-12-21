param()
$ErrorActionPreference = 'Stop'
$modelDir = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$workspaceDir = (Resolve-Path -LiteralPath (Join-Path $modelDir '..\..')).Path
$launcherDir = Join-Path $modelDir 'evaluation_outputs\launcher'
New-Item -ItemType Directory -Path $launcherDir -Force | Out-Null
$pythonExe = (& py -3 -B -c 'import sys; print(sys.executable)').Trim()
if ($LASTEXITCODE -ne 0) { throw 'Python discovery failed' }
$tag = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$stdoutPath = Join-Path $launcherDir "$tag`_stdout.log"
$stderrPath = Join-Path $launcherDir "$tag`_stderr.log"
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$worker = Start-Process -FilePath $pythonExe -ArgumentList @('-B', '06_DL/M1/M1_Evaluate.py', 'run') `
    -WorkingDirectory $workspaceDir -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath -WindowStyle Hidden -PassThru
# The evaluator holds an OS-level lock; a second launch cannot write predictions.
@{ pid = $worker.Id; stdout = $stdoutPath; stderr = $stderrPath; started_utc = $tag } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $launcherDir 'latest.json') -Encoding UTF8
Write-Output "M1_STAGE12_LAUNCHED pid=$($worker.Id) stdout=$stdoutPath stderr=$stderrPath"
