<#
Copy one run's logs, results and filtered data from the GPU machine to this laptop, then check every file arrived.
Checkpoints are NOT copied: the GPU machine publishes them to the private Hugging Face repo (configs/base.yaml ops.hub_repo;
pipeline.sh publish), which is faster and does not depend on this laptop's connection.
Run from C:\projects\text2sql-RL\script in PowerShell:

  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234                  # current full run, now
  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234 -Sample          # current sample rehearsal
  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234 -WaitFor arm3    # wait until step arm3 is DONE/FAILED, then pull
  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234 -Run run_20261212_213000   # a specific run
  -IncludeCheckpoints   also copy the checkpoints here (slow; normally they are fetched from the hub when needed)
  -IncludeMerged        with -IncludeCheckpoints: also the merged Arm 1 model (~9 GB; otherwise rebuilt from its adapter)

Lands in pulled\<run_id>\ (the run folder is already timestamped; pulling again refreshes it with the newer files).
Prints "SAFE TO DESTROY" only when every pulled file arrived here with the same size AND every checkpoint is verified on the
hub (runs/<run>/HUB_SYNCED.txt newer than every checkpoint file), or the checkpoints were copied here.
Checkpoints later: hf download <ops.hub_repo> --include "runs/<run>/checkpoints/*" --local-dir .
#>
param(
    [Parameter(Mandatory = $true)][string]$HostName,
    [Parameter(Mandatory = $true)][int]$Port,
    [string]$User = "root",
    [string]$Remote = "/workspace/script",
    [string]$Run = "",
    [switch]$Sample,
    [string]$WaitFor = "",
    [int]$PollSeconds = 300,
    [switch]$IncludeCheckpoints,
    [switch]$IncludeMerged
)
$ErrorActionPreference = "Stop"
$target = "$User@$HostName"
$sshArgs = @("-p", $Port, "-o", "ServerAliveInterval=30", $target)

if (-not $Run) {
    $pointer = if ($Sample) { "CURRENT_sample" } else { "CURRENT_real" }
    $Run = (ssh @sshArgs "cat $Remote/runs/$pointer 2>/dev/null" | Out-String).Trim()
    if (-not $Run) { Write-Host "No current run found on the GPU machine (runs/$pointer)." -ForegroundColor Red; exit 1 }
}
Write-Host "Run: $Run"

if ($WaitFor) {
    while ($true) {
        $s = ssh @sshArgs "tail -n 1 $Remote/runs/$Run/logs/$WaitFor.status 2>/dev/null"
        Write-Host "$(Get-Date -Format HH:mm) ${WaitFor}: $s"
        if ($s -match "DONE|FAILED") { break }
        Start-Sleep -Seconds $PollSeconds
    }
}

$dest = Join-Path (Split-Path $PSScriptRoot -Parent) "pulled\$Run"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
if ($IncludeCheckpoints) {
    $skip = if ($IncludeMerged) { "" } else { "-not -path '*/merged/*'" }
    $tarSkip = if ($IncludeMerged) { "" } else { "--exclude='*/merged'" }
} else {
    $skip = "-not -path './checkpoints/*'"
    $tarSkip = "--exclude='./checkpoints'"
}

Write-Host "Packing on the GPU machine..."
ssh @sshArgs "cd $Remote/runs/$Run && (find . -type f $skip -printf '%s %P\n' 2>/dev/null | sort -k2 > /tmp/manifest.txt; tar czf /tmp/pull.tgz $tarSkip --ignore-failed-read . 2>/dev/null; true)"
Write-Host "Downloading..."
scp -P $Port "${target}:/tmp/manifest.txt" "${target}:/tmp/pull.tgz" "$dest\"
tar -xzf "$dest\pull.tgz" -C $dest
ssh @sshArgs "rm -f /tmp/pull.tgz /tmp/manifest.txt"   # do not leave a copy of the run on the GPU machine's disk

# Verify: every remote file must exist locally with the same size.
# NOT $remote: PowerShell names ignore case, and [string]$Remote would squash the list into one string
$remoteFiles = @(Get-Content "$dest\manifest.txt" | Where-Object { $_ -match '^\d+ ' })
$bad = @()
foreach ($line in $remoteFiles) {
    $size, $path = $line -split ' ', 2
    $local = Join-Path $dest ($path -replace '/', '\')
    if (-not (Test-Path -LiteralPath $local)) { $bad += "missing  $path" }
    elseif ((Get-Item -LiteralPath $local).Length -ne [int64]$size) { $bad += "size     $path" }
}
if ($bad.Count -eq 0) {
    Remove-Item "$dest\pull.tgz"
    $gb = [math]::Round(((Get-ChildItem $dest -Recurse -File | Measure-Object Length -Sum).Sum) / 1GB, 2)
    Write-Host "OK: all $($remoteFiles.Count) files arrived ($gb GB) -> $dest" -ForegroundColor Green
    if ($IncludeCheckpoints) {
        Write-Host "SAFE TO DESTROY (if every step you need has run)." -ForegroundColor Green
    } else {
        # Checkpoints stayed on the GPU machine: safe only if the hub holds a verified copy of every one of them.
        $hub = (ssh @sshArgs "cd $Remote/runs/$Run && if [ ! -d checkpoints ]; then echo NONE; elif [ -f HUB_SYNCED.txt ] && [ -z `"`$(find checkpoints -type f -newer HUB_SYNCED.txt -not -path '*/merged/*' -not -path '*/sft_run/*' -not -path '*/smoke_*' | head -1)`" ]; then cat HUB_SYNCED.txt; else echo NOT_SYNCED; fi" | Out-String).Trim()
        if ($hub -eq "NONE") {
            Write-Host "SAFE TO DESTROY (no checkpoints in this run)." -ForegroundColor Green
        } elseif ($hub -like "repo=*") {
            Write-Host "Checkpoints verified on the hub: $hub" -ForegroundColor Green
            Write-Host "SAFE TO DESTROY (if every step you need has run)." -ForegroundColor Green
        } else {
            Write-Host "NOT SAFE TO DESTROY: checkpoints are not verified on the hub yet. On the GPU machine:" -ForegroundColor Yellow
            Write-Host "  HF_TOKEN=<write token> bash scripts/pipeline.sh publish $Run" -ForegroundColor Yellow
            Write-Host "  (or pull them here with -IncludeCheckpoints; for a throwaway rehearsal you can ignore this)" -ForegroundColor Yellow
        }
    }
} else {
    $bad | Select-Object -First 20 | ForEach-Object { Write-Host $_ -ForegroundColor Red }
    Write-Host "NOT SAFE: $($bad.Count) of $($remoteFiles.Count) files missing or different. Run the script again." -ForegroundColor Red
    exit 1
}
