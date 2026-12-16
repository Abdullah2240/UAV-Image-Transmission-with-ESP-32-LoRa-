#!/usr/bin/env bash
# Linux GPU PC (Ubuntu): the whole run, from a fresh clone to results on GitHub. From the project folder:
#   git pull && bash tmp/next.sh
# Steps: checks -> setup (asks the sudo password once) -> downloads (resume after cut-offs) -> prepare photos
# -> train -> upload. Progress goes to GitHub branch lab-log every 10 minutes and right after training ends.
# Safe to run again: finished steps are skipped. Long run: start it inside tmux (see tmp/README.md).
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
LOG="$ROOT/lab/train-output.log"
NAME=sar_yolo11n
STATE_FILE=$(mktemp)
stop() { echo -e "\e[31mSTOP: $*\e[0m"; push_status "stopped: $*"; exit 1; }
say() { echo -e "\e[36m== $(date +%H:%M:%S) $*\e[0m"; echo "$*" > "$STATE_FILE"; }
START=$(date +%s)
rx_bytes() { awk 'NR>2 && $1 !~ /^lo:/ {sum += $2} END {print sum+0}' /proc/net/dev; }
ticker() {  # one status line every 30 s on the main screen, so a quiet step never looks frozen
  local prev now
  prev=$(rx_bytes)
  while sleep 30; do
    now=$(rx_bytes)
    printf '\e[90m   .. %s | %s | %dm elapsed | net %d MB in 30 s | venv %s | data %s | prepared %s photos | gpu %s\e[0m\n' \
      "$(date +%H:%M:%S)" "$(cat "$STATE_FILE" 2>/dev/null)" $(( ($(date +%s) - START) / 60 )) $(( (now - prev) / 1048576 )) \
      "$(du -sh .venv-lab 2>/dev/null | cut -f1)" "$(du -sh detector/data 2>/dev/null | cut -f1)" \
      "$(find detector/data/sar/images -type f 2>/dev/null | wc -l)" \
      "$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null)"
    prev=$now
  done
}

push_status() {  # snapshot -> branch lab-log, without touching main or the working tree
  local snap idx csv rounds tree parent commit
  snap=$(mktemp -d); idx=$(mktemp -u)
  csv=$(ls -t detector/runs/*/results.csv 2>/dev/null | head -1)
  rounds=0; [ -n "$csv" ] && rounds=$(( $(wc -l < "$csv") - 1 ))
  {
    echo "updated: $(date '+%Y-%m-%d %H:%M:%S')   host: $(hostname)"
    echo "state: $1"
    echo "rounds done: $rounds / 100"
    echo "downloaded: heridal $(du -sh detector/data/raw/heridal* 2>/dev/null | awk '{print $1}' | tr '\n' ' ')| afo $(du -sh detector/data/raw/afo 2>/dev/null | cut -f1) | prepared images $(find detector/data/sar/images -type f 2>/dev/null | wc -l)"
    echo "gpu (use, memory, temp): $(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null)"
    echo "free disk: $(df -BG --output=avail . | tail -1 | tr -d ' ')"
  } > "$snap/status.txt"
  [ -f "$LOG" ] && tail -n 200 "$LOG" | tr '\r' '\n' | tail -n 200 > "$snap/output-tail.txt"
  [ -n "$csv" ] && cp "$csv" "$snap/results.csv"
  GIT_INDEX_FILE=$idx git --work-tree="$snap" add -A . 2>/dev/null
  tree=$(GIT_INDEX_FILE=$idx git write-tree)
  parent=$(git rev-parse -q --verify refs/heads/lab-log)
  commit=$(git commit-tree "$tree" ${parent:+-p "$parent"} -m "lab status: $1")
  git update-ref refs/heads/lab-log "$commit"
  git push -q -f origin refs/heads/lab-log:refs/heads/lab-log 2>/dev/null || true
  rm -rf "$snap" "$idx"
}

say "Project: $ROOT   code: $(git log --oneline -1)"

say "0. Checks (everything a person must fix, before anything long starts)"
bad=()
[ -n "$(git config user.name)" ] || bad+=('Git name:  git config --global user.name "Abdullah2240"')
[ -n "$(git config user.email)" ] || bad+=('Git email: git config --global user.email "<your GitHub email>"')
[ -z "$(git status --porcelain --untracked-files=no)" ] || bad+=('Project files were edited here (the upload would fail):  git stash')
if command -v nvidia-smi >/dev/null; then
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "$drv" -ge 570 ] || bad+=("NVIDIA driver $drv is too old: sudo ubuntu-drivers install, then reboot")
else
  bad+=("NVIDIA driver missing: sudo ubuntu-drivers install, then reboot")
fi
free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
[ "$free" -ge 40 ] || bad+=("Only ${free} GB free here, about 50 GB needed")
command -v python3 >/dev/null || bad+=("python3 missing: sudo apt install python3 python3-venv")
if [ ${#bad[@]} -gt 0 ]; then
  echo -e "\e[31mSTOP: fix these first, then run this again:\e[0m"; printf '   %s\n' "${bad[@]}"; exit 1
fi
git push --dry-run -q 2>/dev/null || stop "GitHub sign-in failed. Run: git push --dry-run  and sign in (token as password)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "   free disk: ${free} GB   git: OK"
push_status "starting"
# progress snapshot every 10 minutes through every step (setup, downloads, preparing photos, training)
( while sleep 600; do push_status "$(cat "$STATE_FILE" 2>/dev/null)"; done ) &
REPORTER=$!
ticker &
TICKER=$!
trap 'kill $REPORTER $TICKER 2>/dev/null; rm -f "$STATE_FILE"' EXIT

say "1a. Network check (PyPI and the PyTorch server)"
reach() { curl -sS -o /dev/null -m 15 "$@" 2>/dev/null; }
for url in https://pypi.org/simple/pip/ https://download.pytorch.org/whl/cu128/torch/; do
  if reach "$url"; then echo "   OK  $url"
  elif reach -4 "$url"; then
    echo "   $url works only over IPv4: this network's IPv6 route is broken (pip then hangs silently)"
    if ! grep -q '^precedence ::ffff:0:0/96 100' /etc/gai.conf 2>/dev/null; then
      echo "   making this PC prefer IPv4 (adds one line to /etc/gai.conf; delete it to undo)"
      echo 'precedence ::ffff:0:0/96 100' | sudo tee -a /etc/gai.conf >/dev/null || stop "could not change /etc/gai.conf"
    fi
  else
    stop "cannot reach $url at all: this network blocks it. Use a phone hotspot for the setup step, then run again"
  fi
done

say "1. Setup (once)"
export PIP_RESUME_RETRIES=1000 PIP_RETRIES=50 PIP_TIMEOUT=60  # big downloads keep resuming on a flaky network
CHECK='import sys, torch, torchvision; v = sys.version_info[:2]; ok = torch.cuda.is_available() and v[0] == 3 and 10 <= v[1] <= 13; print("%d.%d" % v if ok else "no")'
if ! { [ -x .venv-lab/bin/python ] && .venv-lab/bin/python -c "import torch, ultralytics; assert torch.cuda.is_available()" 2>/dev/null; }; then
  echo "   looking for a PyTorch with CUDA already on this PC (saves a 3-4 GB download)"
  for lib in $(find /home /opt /usr/local /usr/lib -path '*site-packages/torch/lib/libtorch_cuda.so' 2>/dev/null | grep -v "$ROOT/.venv-lab"); do
    site=$(dirname "$(dirname "$(dirname "$lib")")")
    py=$(ls "$site"/../../../bin/python3 2>/dev/null | head -1)
    [ -x "$py" ] || continue
    ver=$("$py" -c "$CHECK" 2>/dev/null | tail -1)
    echo "   found: $site  ->  ${ver}"
    case "$ver" in 3.*) ;; *) continue ;; esac
    rm -rf .venv-lab && "$py" -m venv .venv-lab && echo "$site" > ".venv-lab/lib/python$ver/site-packages/borrowed.pth"
    .venv-lab/bin/python -m pip install -q ultralytics==8.4.226 pillow numpy huggingface_hub pytest
    if .venv-lab/bin/python -c "import torch, ultralytics; assert torch.cuda.is_available()" 2>/dev/null; then
      echo "   using that PyTorch (it is not changed)"; break
    fi
  done
fi
if ! { [ -x .venv-lab/bin/python ] && .venv-lab/bin/python -c "import torch, ultralytics; assert torch.cuda.is_available()" 2>/dev/null; }; then
  echo "   none found: downloading PyTorch"
  rm -rf .venv-lab
  bash lab/setup_ubuntu.sh || stop "setup failed: send a photo of the text above"
fi
PY="$ROOT/.venv-lab/bin/python"
"$PY" -c "import torch; print('   torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0))"

say "2. Data"
RAW=detector/data/raw; mkdir -p "$RAW"
get() {  # url file size: keeps resuming until the whole file is there (the server cuts long downloads)
  while [ ! -f "$2" ] || [ "$(stat -c %s "$2")" -lt "$3" ]; do
    curl -f -L -C - --connect-timeout 30 --speed-limit 20000 --speed-time 30 -o "$2" "$1" || { echo "   cut off, continuing..."; sleep 3; }
  done
}
if [ ! -d "$RAW/heridal" ]; then
  echo "   HERIDAL (8.3 GB)"
  get "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1" "$RAW/heridal.zip" 8311735812
  rm -rf "$RAW/heridal_tmp"; mkdir -p "$RAW/heridal_tmp"
  unzip -q "$RAW/heridal.zip" -d "$RAW/heridal_tmp" || stop "could not unzip HERIDAL"
  mv "$RAW/heridal_tmp" "$RAW/heridal" && rm "$RAW/heridal.zip"
fi
if [ ! -f "$RAW/afo/samples.json" ]; then
  echo "   AFO, people in water (about 2 GB)"
  for i in 1 2 3 4 5 6 7 8 9 10; do
    "$PY" -c "from huggingface_hub import snapshot_download as d; d('Voxel51/AFO-Aerial_Floating_Objects', repo_type='dataset', local_dir='$RAW/afo')" && break
    echo "   AFO download cut off, try $i of 10, continuing in 20 s"; sleep 20
  done
  [ -f "$RAW/afo/samples.json" ] || stop "AFO download failed 10 times"
fi
if [ ! -f detector/data/sar/summary.json ]; then
  echo "   preparing the training set (15-30 min)"
  (cd detector && "$PY" build_dataset.py) || stop "preparing the photos failed"
fi

say "3. Training $NAME, 100 rounds   $(date)   (also in lab/train-output.log)"
(cd detector && "$PY" train.py --device 0 --epochs 100 --batch 32 --workers 8 --name "$NAME") 2>&1 | tee "$LOG"
code=${PIPESTATUS[0]}
if [ "$code" -ne 0 ] && grep -qi "out of memory" "$LOG"; then
  say "out of graphics memory: trying again with batch 16"
  (cd detector && "$PY" train.py --device 0 --epochs 100 --batch 16 --workers 8 --name "$NAME") 2>&1 | tee "$LOG"
  code=${PIPESTATUS[0]}
fi
[ "$code" -eq 0 ] || stop "training failed: the error is on GitHub branch lab-log (output-tail.txt)"
push_status "training finished"

say "4. Upload"
git add -f "detector/results/$NAME"
git commit -q -m "results: $NAME trained on $(hostname)" || echo "nothing new to commit"
git pull -q --rebase && git push -q || stop "upload failed: the model is safe in detector/results/$NAME"
push_status "results uploaded"
echo -e "\e[32mALL DONE $(date): results are on GitHub (detector/results/$NAME)\e[0m"
