<#
Copy one run (logs, results, checkpoints, filtered data) from the GPU machine to this laptop, then check every file arrived.
Run from C:\projects\text2sql-RL\script in PowerShell:

  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234                  # current full run, now
  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234 -Sample          # current sample rehearsal
  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234 -WaitFor arm3    # wait until step arm3 is DONE/FAILED, then pull
  .\scripts\pull_results.ps1 -HostName 1.2.3.4 -Port 41234 -Run run_20261212_213000   # a specific run
  -IncludeMerged   also the merged Arm 1 model (~9 GB; otherwise rebuilt from its saved adapter by re-running the base stage)

Lands in pulled\<run_id>\ (the run folder is already timestamped; pulling again refreshes it with the newer files).
Prints "SAFE TO DESTROY" only when every file of the run on the GPU machine arrived here with the same size.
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
$skip = if ($IncludeMerged) { "" } else { "-not -path '*/merged/*'" }
$tarSkip = if ($IncludeMerged) { "" } else { "--exclude='*/merged'" }

Write-Host "Packing on the GPU machine..."
ssh @sshArgs "cd $Remote/runs/$Run && (find . -type f $skip -printf '%s %P\n' 2>/dev/null | sort -k2 > /tmp/manifest.txt; tar czf /tmp/pull.tgz $tarSkip --ignore-failed-read . 2>/dev/null; true)"
Write-Host "Downloading..."
scp -P $Port "${target}:/tmp/manifest.txt" "${target}:/tmp/pull.tgz" "$dest\"
tar -xzf "$dest\pull.tgz" -C $dest

# Verify: every remote file must exist locally with the same size.
$remote = Get-Content "$dest\manifest.txt" | Where-Object { $_ -match '^\d+ ' }
$bad = @()
foreach ($line in $remote) {
    $size, $path = $line -split ' ', 2
    $local = Join-Path $dest ($path -replace '/', '\')
    if (-not (Test-Path -LiteralPath $local)) { $bad += "missing  $path" }
    elseif ((Get-Item -LiteralPath $local).Length -ne [int64]$size) { $bad += "size     $path" }
}
if ($bad.Count -eq 0) {
    Remove-Item "$dest\pull.tgz"
    $gb = [math]::Round(((Get-ChildItem $dest -Recurse -File | Measure-Object Length -Sum).Sum) / 1GB, 2)
    Write-Host "OK: all $($remote.Count) files arrived ($gb GB) -> $dest" -ForegroundColor Green
    Write-Host "SAFE TO DESTROY (if every step you need has run)." -ForegroundColor Green
} else {
    $bad | Select-Object -First 20 | ForEach-Object { Write-Host $_ -ForegroundColor Red }
    Write-Host "NOT SAFE: $($bad.Count) of $($remote.Count) files missing or different. Run the script again." -ForegroundColor Red
    exit 1
}
