# Full training run for a Windows PC with a poor network or a small system disk. From the repo root:
#   powershell -ExecutionPolicy Bypass -File lab\run_windows_auto.ps1
# Finds the project on any drive, keeps all temporary files on that drive, reuses a PyTorch that is already on the PC
# (without changing it), resumes cut-off downloads, then runs run_windows.ps1. Safe to start again at any time.
#   -DataOnly: stop once the training set is built.
param([switch]$DataOnly)
$dataOnlyArg = if ($DataOnly) { @('-DataOnly') } else { @() }
& {
Write-Host 'Looking for the project folder on all drives...'
$drives = @(Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Free -gt 40GB } | Sort-Object Free -Descending)
$s = $null
foreach ($d in $drives) {
  $s = Get-ChildItem $d.Root -Recurse -Depth 6 -Filter run_windows.ps1 -ErrorAction SilentlyContinue | Where-Object { $_.Directory.Name -eq 'lab' } | Select-Object -First 1
  if ($s) { break }
}
if (-not $s) { Write-Host 'STOP: project folder not found on any drive with 40 GB free' -ForegroundColor Red; $drives | Format-Table Name, Free; return }
Set-Location (Split-Path (Split-Path $s.FullName))
$tmp = Join-Path $d.Root 'lora-tmp'
Write-Host "Project: $(Get-Location)   free: $([math]::Round($d.Free / 1GB)) GB" -ForegroundColor Green
New-Item -ItemType Directory -Force $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp; $env:PIP_CACHE_DIR = "$tmp\pip"
$env:PIP_RESUME_RETRIES = '1000'; $env:PIP_RETRIES = '50'; $env:PIP_TIMEOUT = '60'

Write-Host '== 0. Checks before anything long starts' -ForegroundColor Cyan
$bad = @()
if (-not (git config user.name)) { $bad += 'Git name not set:   git config --global user.name "Abdullah2240"' }
if (-not (git config user.email)) { $bad += 'Git email not set:  git config --global user.email "<your GitHub email>"' }
if (git status --porcelain --untracked-files=no) { $bad += 'Project files were edited on this PC (the upload would fail):  git stash' }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { $bad += 'NVIDIA driver missing: install it from nvidia.com, then restart' }
else {
  $drv = [int](((nvidia-smi --query-gpu=driver_version --format=csv,noheader) | Select-Object -First 1).Split('.')[0])
  if ($drv -lt 570) { $bad += "NVIDIA driver $drv is too old: install 570 or newer, then restart" }
}
if ($bad) {
  Write-Host 'STOP: fix these first, then paste/run this again:' -ForegroundColor Red
  $bad | ForEach-Object { Write-Host "   $_" -ForegroundColor Red }
  return
}
Write-Host '   Git name, email, project files, graphics driver: OK' -ForegroundColor Green

Write-Host '== 1. GitHub login (a sign-in window may open)' -ForegroundColor Cyan
git remote set-url origin https://Abdullah2240@github.com/Abdullah2240/UAV-Image-Transmission-with-ESP-32-LoRa-.git
git push --dry-run
if ($LASTEXITCODE -ne 0) { Write-Host 'STOP: GitHub login failed' -ForegroundColor Red; return }

function Get-BigFile($url, $file, $size) {
  while (-not (Test-Path $file) -or (Get-Item $file).Length -lt $size) {
    curl.exe -f -L -C - --connect-timeout 30 --speed-limit 20000 --speed-time 30 -o $file $url
    if ($LASTEXITCODE -ne 0) { Write-Host 'cut off, continuing from the same place...'; Start-Sleep 3 }
  }
}
$check = "import sys, torch, torchvision; v = sys.version_info[:2]; ok = torch.cuda.is_available() and v[0] == 3 and v[1] in (10, 11, 12, 13) and int(torch.__version__.split('.')[0]) == 2; print('%d.%d' % v if ok else 'no')"
$mine = '.venv-lab\Scripts\python.exe'

Write-Host '== 2. PyTorch: looking for a copy already on this PC (a few minutes)' -ForegroundColor Cyan
$ready = (Test-Path $mine) -and ((& $mine -c $check 2>$null | Select-Object -Last 1) -match '^3\.')
if (-not $ready) {
  foreach ($dll in (@('C:\Users', 'D:\', 'E:\') | Where-Object { Test-Path $_ } | ForEach-Object { where.exe /r $_ torch_cuda.dll 2>$null })) {
    $site = Split-Path (Split-Path (Split-Path $dll))
    $base = Split-Path (Split-Path $site)
    $py = "$base\Scripts\python.exe", "$base\python.exe" | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $py) { continue }
    $ver = & $py -c $check 2>$null | Select-Object -Last 1
    Write-Host "   $base : $ver"
    if ($ver -notmatch '^3\.') { continue }
    if (Test-Path "$base\Library\bin") { $env:PATH = "$base\Library\bin;$env:PATH" }
    & py "-$ver" -c 'print(1)' 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) { & py "-$ver" -m venv --clear .venv-lab } else { & $py -m venv --clear .venv-lab }
    Set-Content -Encoding ASCII .venv-lab\Lib\site-packages\borrowed.pth $site
    $ready = (& $mine -c $check 2>$null | Select-Object -Last 1) -match '^3\.'
    if ($ready) { Write-Host '   using this copy (nothing in it is changed)' -ForegroundColor Green; break }
  }
}
if (-not $ready) {
  Write-Host '   none usable: downloading it (2.7 GB)'
  $f = "$tmp\torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"
  Get-BigFile 'https://download-r2.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl' $f 2753189216
  if ((Get-FileHash $f).Hash -ne '7C78215C3AF4F62E63F2B2E360F1722FC719B0853C7AC22666483D9810613A4C') { Remove-Item $f; Write-Host 'STOP: download damaged and deleted, paste this again' -ForegroundColor Red; return }
  py -3.12 -m venv --clear .venv-lab
  & $mine -m pip install -q --upgrade pip
  & $mine -m pip install $f torchvision==0.26.0 --extra-index-url https://download.pytorch.org/whl/cu128
  if ((& $mine -c $check 2>$null | Select-Object -Last 1) -notmatch '^3\.') { Write-Host 'STOP: PyTorch cannot use the graphics card' -ForegroundColor Red; return }
}
Write-Host '== PyTorch ready, graphics card works' -ForegroundColor Green

Write-Host '== 3. HERIDAL photos (8.3 GB)' -ForegroundColor Cyan
$raw = 'detector\data\raw'
New-Item -ItemType Directory -Force $raw | Out-Null
if (-not (Test-Path "$raw\heridal")) {
  Get-BigFile 'https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1' "$raw\heridal.zip" 8311735812
  New-Item -ItemType Directory -Force "$raw\heridal_tmp" | Out-Null
  tar.exe -xf "$raw\heridal.zip" -C "$raw\heridal_tmp"
  if ($LASTEXITCODE -ne 0) { Write-Host 'STOP: could not unzip HERIDAL' -ForegroundColor Red; return }
  Rename-Item "$raw\heridal_tmp" heridal
  Remove-Item "$raw\heridal.zip"
}

Write-Host '== 4. Everything else: second dataset, training, upload' -ForegroundColor Cyan
foreach ($try in 1..20) {
  powershell -ExecutionPolicy Bypass -File lab\run_windows.ps1 @dataOnlyArg
  if ($LASTEXITCODE -eq 0) { Write-Host 'ALL DONE' -ForegroundColor Green; return }
  # only a cut-off download is worth another try; anything else needs a person
  $last = Get-Content lab\windows-run.log -Tail 40 -ErrorAction SilentlyContinue | Out-String
  if ($last -notmatch 'download failed|install failed|upgrade failed|unzip failed|Connection|timed out|10054') { break }
  Write-Host "try $try : a download was cut off, trying again in 20 s..."; Start-Sleep 20
}
Write-Host 'STOPPED: this is not a network problem, retrying will not help. Send a photo of the red text above.' -ForegroundColor Red
}
