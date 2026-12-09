#!/usr/bin/env bash
# Commits detector/results/<name> (trained model + metrics + plots, a few MB) and pushes it to GitHub.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME="${1:?usage: push_results.sh <results-folder-name>}"
DIR="detector/results/$NAME"
[ -d "$DIR" ] || { echo "no $DIR"; exit 1; }
git add -f "$DIR"           # -f: *.pt is ignored repo-wide, but these results are meant to be shared
[ -d firmware/components ] && git add -f firmware/components || true
git commit -m "results: $NAME trained on $(hostname)" || { echo "nothing new to commit"; exit 0; }
git pull --rebase -q
git push
echo "pushed $DIR"
