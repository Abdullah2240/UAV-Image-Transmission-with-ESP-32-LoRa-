# Windows version of the lab training run (setup + data + training + push), for a Windows PC with an RTX GPU.
# From the repo root, in PowerShell:
#   powershell -ExecutionPolicy Bypass -File lab\run_windows.ps1 -Smoke                 # 10-20 min check first
#   powershell -ExecutionPolicy Bypass -File lab\run_windows.ps1 -SardUrl "<roboflow link>"   # full run, unattended
# Safe to rerun: the environment and finished downloads are reused. Output is also saved in lab\windows-run.log.
param(
  [string]$SardUrl = "",
  [int]$Epochs = 100,
  [int]$Batch = 32,
  [string]$Name = "sar_yolo11n",
  [switch]$Smoke,
  [switch]$DataOnly  # stop after the training set is built (tmp\next.ps1 then trains with its own settings)
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Set-Location (Split-Path $PSScriptRoot -Parent)
Start-Transcript -Append -Path "lab\windows-run.log" | Out-Null

function Invoke-Native([string]$what) {
  if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" }
}
# True if the command exits 0; its output and errors are hidden (PowerShell 5.1 would otherwise stop on stderr).
function Test-Native([scriptblock]$cmd) {
  $old = $ErrorActionPreference; $ErrorActionPreference = "Continue"; $global:LASTEXITCODE = 1
  try { & $cmd 2>&1 | Out-Null } catch {}
  $ErrorActionPreference = $old
  return ($LASTEXITCODE -eq 0)
}

Write-Host "== start $(Get-Date)"

Write-Host "== GPU"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
  throw "nvidia-smi not found: install the NVIDIA driver (570 or newer) from nvidia.com, then reboot."
}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
$drv = [int](((nvidia-smi --query-gpu=driver_version --format=csv,noheader) | Select-Object -First 1).Split(".")[0])
if ($drv -lt 570) { throw "Driver $drv is too old for RTX 50-series: install 570 or newer, then reboot." }

Write-Host "== Tools"
foreach ($t in "git", "curl.exe", "tar.exe") {
  if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { throw "$t not found: install it (git: git-scm.com)." }
}
$py = $null
foreach ($v in "3.12", "3.13", "3.11", "3.10") {
  if (Test-Native { py "-$v" -c "print(1)" }) { $py = @("py", "-$v"); break }
}
if (-not $py) { throw "Python 3.10-3.13 not found: install Python 3.12.10 (python.org/downloads/release/python-31210) (tick 'Add to PATH')." }
Write-Host "python: $($py -join ' ')"

Write-Host "== Keep the PC awake while plugged in (training stops if it sleeps)"
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0

Write-Host "== Python environment: .venv-lab"
if (-not (Test-Path ".venv-lab\Scripts\python.exe")) {
  & $py[0] $py[1] -m venv .venv-lab; Invoke-Native "venv"
}
$vpy = (Resolve-Path ".venv-lab\Scripts\python.exe").Path
if (-not (Test-Native { & $vpy -c "import torch, ultralytics" })) {
  & $vpy -m pip install -q --upgrade pip; Invoke-Native "pip upgrade"
  # RTX 50-series (Blackwell) needs PyTorch built for CUDA 12.8 or newer
  & $vpy -m pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu128; Invoke-Native "torch install"
  & $vpy -m pip install -q ultralytics==8.4.226 pillow numpy huggingface_hub pytest; Invoke-Native "package install"
}
& $vpy -c "import torch,sys; ok=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else ''); x=torch.randn(512,512,device='cuda') if ok else None; sys.exit(0 if ok else 1)"
Invoke-Native "CUDA check (driver 570+ and the cu128 PyTorch build are needed)"
& $vpy -m pytest -q detector\tests; Invoke-Native "dataset tests"

Write-Host "== GitHub access (results are pushed at the end)"
git config user.name | Out-Null; Invoke-Native "git user.name not set: git config --global user.name <name>"
git ls-remote origin | Out-Null; Invoke-Native "cannot reach GitHub: sign in (Git Credential Manager pops up on first push, or use gh auth login)"

$raw = "detector\data\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
$free = [math]::Round((Get-PSDrive (Get-Location).Drive.Name).Free / 1GB)
Write-Host "free disk: $free GB"
if ($free -lt 40) { throw "Need about 50 GB free, have $free GB." }

Write-Host "== HERIDAL (8.3 GB, Zenodo, CC BY 3.0)"
if (-not (Test-Path "$raw\heridal")) {
  curl.exe -L -C - --retry 5 -o "$raw\heridal.zip" "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1"
  Invoke-Native "HERIDAL download"
  New-Item -ItemType Directory -Force "$raw\heridal_tmp" | Out-Null
  tar.exe -xf "$raw\heridal.zip" -C "$raw\heridal_tmp"; Invoke-Native "HERIDAL unzip"
  Rename-Item "$raw\heridal_tmp" "heridal"
  Remove-Item "$raw\heridal.zip"
}

Write-Host "== AFO (people in water, Hugging Face, CC BY-NC-SA 3.0)"
if (-not (Test-Path "$raw\afo\samples.json")) {
  & $vpy -c "from huggingface_hub import snapshot_download as d; d('Voxel51/AFO-Aerial_Floating_Objects', repo_type='dataset', local_dir=r'$raw\afo')"
  Invoke-Native "AFO download"
}

Write-Host "== SARD (Roboflow export)"
if ($SardUrl -and -not (Test-Path "$raw\sard")) {
  curl.exe -L --retry 5 -o "$raw\sard.zip" $SardUrl; Invoke-Native "SARD download"
  New-Item -ItemType Directory -Force "$raw\sard_tmp" | Out-Null
  tar.exe -xf "$raw\sard.zip" -C "$raw\sard_tmp"; Invoke-Native "SARD unzip"
  Rename-Item "$raw\sard_tmp" "sard"
  Remove-Item "$raw\sard.zip"
} elseif (-not (Test-Path "$raw\sard")) {
  Write-Host "   skipped: pass -SardUrl to include SARD (see lab\README.md)"
}

Write-Host "== Building the training set"
Push-Location detector
& $vpy build_dataset.py; Invoke-Native "build_dataset"
if ($DataOnly) { Pop-Location; Write-Host "== Data ready $(Get-Date)"; Stop-Transcript | Out-Null; exit 0 }

if ($Smoke) { $Epochs = 3; $Name = "smoke" }
Write-Host "== Training $Name ($Epochs epochs) $(Get-Date)"
& $vpy train.py --device 0 --epochs $Epochs --batch $Batch --workers 4 --name $Name; Invoke-Native "training"
Pop-Location

if ($Smoke) {
  Write-Host "== Smoke test passed $(Get-Date). Now run the full training (without -Smoke)."
} else {
  Write-Host "== Pushing results"
  $dir = "detector/results/$Name"
  git add -f $dir; Invoke-Native "git add"
  git commit -m "results: $Name trained on $env:COMPUTERNAME"
  if ($LASTEXITCODE -eq 0) {
    git pull --rebase -q; Invoke-Native "git pull"
    git push; Invoke-Native "git push"
    Write-Host "== finished $(Get-Date): pushed $dir"
  } else {
    Write-Host "nothing new to commit"
  }
}
Stop-Transcript | Out-Null
