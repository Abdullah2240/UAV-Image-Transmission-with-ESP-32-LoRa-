# Current step (15 Dec, 2nd try): the photos are prepared, so go straight to training, then upload the results.
# Fixes: no loader worker processes (they hung) + disk cache; batch 16 (32 ran out of graphics memory); no pinned memory on Windows; if training still fails it retries once with workers 0; the log is
# pushed to branch lab-log right after training ends or fails.
# While it runs, progress goes to the GitHub branch "lab-log" every 10 minutes (log tail, rounds done, GPU).
Set-Location (Split-Path $PSScriptRoot -Parent)
$root = (Get-Location).Path
Write-Host "Project: $root   code: $(git log --oneline -1)" -ForegroundColor Cyan
$py = Join-Path $root '.venv-lab\Scripts\python.exe'
if (-not (Test-Path $py) -or -not (Test-Path detector\data\sar\summary.json)) {
  Write-Host '== First run on this PC: setup, downloads and preparing the photos (1-2 h, needs no input after the GitHub sign-in)' -ForegroundColor Cyan
  powershell -ExecutionPolicy Bypass -File lab\run_windows_auto.ps1 -DataOnly
  if (-not (Test-Path detector\data\sar\summary.json)) { Write-Host 'STOP: setup or data step failed: send a photo of the red text above' -ForegroundColor Red; return }
}
if (-not (git config user.name)) { Write-Host 'STOP: git config --global user.name "Abdullah2240"' -ForegroundColor Red; return }
$log = Join-Path $root 'lab\train-output.log'

# progress reporter: pushes a status snapshot to branch lab-log (main is not touched): every 10 min in a background
# job, and once more right after training ends or fails
$pushStatus = {
  param($root, $log, $note)
  Set-Location $root
  $snap = Join-Path $env:TEMP 'lab-log-snapshot'
  $index = Join-Path $env:TEMP 'lab-log-index'
  New-Item -ItemType Directory -Force $snap | Out-Null
  $csv = Get-ChildItem detector\runs -Recurse -Filter results.csv -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
  $rounds = if ($csv) { (Get-Content $csv.FullName | Measure-Object -Line).Lines - 1 } else { 0 }
  $gpu = (nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader) -join ' '
  "updated: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`nstate: $note`nrounds done: $rounds / 100`ngpu (use, memory, temp): $gpu`nfree disk: $([math]::Round((Get-PSDrive (Get-Location).Drive.Name).Free / 1GB)) GB" |
    Set-Content -Encoding UTF8 "$snap\status.txt"
  if (Test-Path $log) { Get-Content $log -Tail 200 | Set-Content -Encoding UTF8 "$snap\output-tail.txt" }
  if ($csv) { Copy-Item $csv.FullName "$snap\results.csv" -Force }
  $env:GIT_INDEX_FILE = $index
  git --work-tree=$snap add -A . 2>$null
  $tree = git write-tree
  $parent = git rev-parse -q --verify refs/heads/lab-log 2>$null
  $commit = if ($parent) { git commit-tree $tree -p $parent -m "lab status: $note" } else { git commit-tree $tree -m "lab status: $note" }
  git update-ref refs/heads/lab-log $commit
  Remove-Item Env:GIT_INDEX_FILE
  git push -q -f origin refs/heads/lab-log:refs/heads/lab-log 2>$null
}
$reporter = Start-Job -ArgumentList $root, $log, $pushStatus.ToString() -ScriptBlock {
  param($root, $log, $code)
  $push = [scriptblock]::Create($code)
  while ($true) { Start-Sleep 600; & $push $root $log 'training' }
}
& $pushStatus $root $log 'starting'
Write-Host 'Progress reporter started (GitHub branch lab-log, every 10 min).' -ForegroundColor Green

$code = 1
# No loader worker processes: on this PC they hung at the start of round 1 (15 Dec, 40 min at 0% GPU).
# The disk cache (about 20 GB, made once) keeps loading fast without them. Try 2 uses batch 8 if memory runs out.
foreach ($try in @(@{batch = 16; workers = 0}, @{batch = 8; workers = 0})) {
  $batch = $try.batch; $workers = $try.workers
  Write-Host 'Graphics card before training (other programs listed here also use its memory):'
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  Write-Host "== Training, batch $batch, $workers loader workers, $(Get-Date)   (output also in lab\train-output.log)" -ForegroundColor Cyan
  Push-Location detector
  & $py train.py --device 0 --epochs 100 --batch $batch --workers $workers --cache disk --name sar_yolo11n 2>&1 | Tee-Object -FilePath $log
  $code = $LASTEXITCODE
  Pop-Location
  & $pushStatus $root $log $(if ($code -eq 0) { 'training finished' } else { "training failed (batch $batch, workers $workers)" })
  if ($code -eq 0) { break }
  Copy-Item $log "$log.batch$batch" -Force
}
if ($code -ne 0) {
  Write-Host 'STOP: training failed twice. The error is on GitHub branch lab-log (output-tail.txt).' -ForegroundColor Red
  Stop-Job $reporter; return
}
Write-Host '== Uploading results' -ForegroundColor Cyan
git add -f detector/results/sar_yolo11n
git commit -m "results: sar_yolo11n trained on $env:COMPUTERNAME"
git pull --rebase -q
git push
if ($LASTEXITCODE -eq 0) { Write-Host 'ALL DONE: results are on GitHub' -ForegroundColor Green } else { Write-Host 'STOP: upload failed, the model is safe in detector\results\sar_yolo11n' -ForegroundColor Red }
& $pushStatus $root $log 'results uploaded'; Stop-Job $reporter
