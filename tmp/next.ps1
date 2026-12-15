# Current step (15 Dec, 2nd try): the photos are prepared, so go straight to training, then upload the results.
# Fix in this version: training no longer uses pinned memory on Windows (it crashed the first round).
# While it runs, progress goes to the GitHub branch "lab-log" every 10 minutes (log tail, rounds done, GPU).
Set-Location (Split-Path $PSScriptRoot -Parent)
$root = (Get-Location).Path
Write-Host "Project: $root   code: $(git log --oneline -1)" -ForegroundColor Cyan
$py = Join-Path $root '.venv-lab\Scripts\python.exe'
if (-not (Test-Path $py)) { Write-Host 'STOP: .venv-lab missing: run lab\run_windows_auto.ps1 first' -ForegroundColor Red; return }
if (-not (Test-Path detector\data\sar\summary.json)) { Write-Host 'STOP: photos not prepared yet: run lab\run_windows_auto.ps1' -ForegroundColor Red; return }
if (-not (git config user.name)) { Write-Host 'STOP: git config --global user.name "Abdullah2240"' -ForegroundColor Red; return }
$log = Join-Path $root 'lab\train-output.log'

# progress reporter: a background job that pushes a status snapshot to branch lab-log (main is not touched)
$reporter = Start-Job -ArgumentList $root, $log -ScriptBlock {
  param($root, $log)
  Set-Location $root
  $snap = Join-Path $env:TEMP 'lab-log-snapshot'
  $index = Join-Path $env:TEMP 'lab-log-index'
  while ($true) {
    New-Item -ItemType Directory -Force $snap | Out-Null
    $csv = Get-ChildItem detector\runs -Recurse -Filter results.csv -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    $rounds = if ($csv) { (Get-Content $csv.FullName | Measure-Object -Line).Lines - 1 } else { 0 }
    $gpu = (nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader) -join ' '
    "updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`nrounds done: $rounds / 100`ngpu (use, memory, temp): $gpu`nfree disk: $([math]::Round((Get-PSDrive (Get-Location).Drive.Name).Free / 1GB)) GB" |
      Set-Content -Encoding UTF8 "$snap\status.txt"
    if (Test-Path $log) { Get-Content $log -Tail 150 | Set-Content -Encoding UTF8 "$snap\output-tail.txt" }
    if ($csv) { Copy-Item $csv.FullName "$snap\results.csv" -Force }
    $env:GIT_INDEX_FILE = $index
    git --work-tree=$snap add -A . 2>$null
    $tree = git write-tree
    $parent = git rev-parse -q --verify refs/heads/lab-log 2>$null
    $commit = if ($parent) { git commit-tree $tree -p $parent -m "lab status $(Get-Date -Format 'HH:mm')" } else { git commit-tree $tree -m "lab status" }
    git update-ref refs/heads/lab-log $commit
    Remove-Item Env:GIT_INDEX_FILE
    git push -q -f origin refs/heads/lab-log:refs/heads/lab-log 2>$null
    Start-Sleep 600
  }
}
Write-Host 'Progress reporter started (GitHub branch lab-log, every 10 min).' -ForegroundColor Green

Write-Host "== Training $(Get-Date)   (output also in lab\train-output.log)" -ForegroundColor Cyan
Push-Location detector
& $py train.py --device 0 --epochs 100 --batch 32 --workers 4 --name sar_yolo11n 2>&1 | Tee-Object -FilePath $log
$code = $LASTEXITCODE
Pop-Location
Start-Sleep 5
if ($code -ne 0) {
  Write-Host 'STOP: training failed. Send a photo of the red text; the log is on GitHub branch lab-log.' -ForegroundColor Red
  Start-Sleep 30; Stop-Job $reporter; return
}
Write-Host '== Uploading results' -ForegroundColor Cyan
git add -f detector/results/sar_yolo11n
git commit -m "results: sar_yolo11n trained on $env:COMPUTERNAME"
git pull --rebase -q
git push
if ($LASTEXITCODE -eq 0) { Write-Host 'ALL DONE: results are on GitHub' -ForegroundColor Green } else { Write-Host 'STOP: upload failed, the model is safe in detector\results\sar_yolo11n' -ForegroundColor Red }
Start-Sleep 30; Stop-Job $reporter
