<#
Train MaskablePPO for several seeds, one after another, at BelowNormal priority.

    powershell -ExecutionPolicy Bypass -File scripts\run_ppo_seeds.ps1 -Seeds 0,1,2 -Timesteps 30000000

Run it again after an interruption (e.g. a reboot): finished seeds (DONE file) are skipped and
an unfinished seed resumes from its latest checkpoint. Logs go to logs\<run>.log.
#>
param(
    [int[]]$Seeds = @(0, 1, 2),
    [int]$Timesteps = 30000000,
    [int]$Threads = 6,
    [int]$EnvThreads = 2,
    [string]$Prefix = "ppo-30M"
)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
# Child processes inherit the BelowNormal priority class.
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force logs | Out-Null

foreach ($seed in $Seeds) {
    $name = "$Prefix-seed$seed"
    $runDir = "runs\ppo\$name"
    if (Test-Path "$runDir\DONE") { Write-Host "[$name] already done, skipping"; continue }

    $extra = ""
    $remaining = $Timesteps
    $latest = Get-ChildItem "$runDir\checkpoints\maskable_ppo_*_steps.zip" -ErrorAction SilentlyContinue |
        Sort-Object { [long]($_.BaseName -replace '\D', '') } | Select-Object -Last 1
    if ($latest) {
        $done = [long]($latest.BaseName -replace '\D', '')
        $remaining = $Timesteps - $done
        $extra = "--resume `"$($latest.FullName)`""
        Write-Host "[$name] resuming from $done steps ($remaining left)"
    }
    if ($remaining -le 0) { New-Item "$runDir\DONE" -ItemType File | Out-Null; continue }

    $cmd = "uv run python third_party/jackdaw_examples/train_maskable_ppo.py " +
        "--timesteps $remaining --seed $seed --threads $Threads --env-threads $EnvThreads " +
        "--run-dir runs/ppo --run-name $name --eval-freq 1000000 --checkpoint-freq 2000000 $extra"
    Write-Host "[$name] $(Get-Date -Format s) start: $cmd"
    cmd /c "$cmd >> logs\$name.log 2>&1"
    if ($LASTEXITCODE -eq 0) {
        New-Item "$runDir\DONE" -ItemType File -Force | Out-Null
        Write-Host "[$name] $(Get-Date -Format s) finished"
    } else {
        Write-Host "[$name] $(Get-Date -Format s) exited with code $LASTEXITCODE; stopping"
        exit $LASTEXITCODE
    }
}
