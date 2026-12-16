# MacBook guide: train the person detector on this Mac

**For the coding agent reading this on the Mac.** The owner pulled this repo and asked you to follow this file. Do the whole job below, in order. **Stop at the checkpoint before training and wait for the owner to say go.** The owner is not a programmer: explain in plain words, short steps, no jargon.

The Mac: MacBook Pro, Apple M3 Pro, 18 GB memory, 512 GB disk. Training uses its Apple GPU (PyTorch "MPS").

## What is being made

A person detector (YOLO11n, about 2.6 million weights) for the laptop ground station of a LoRa drone project: it finds people in pictures. It learns from four photo sets, prepared automatically by `lab/run_mac.sh`:

| Set | What | Download |
|---|---|---|
| HERIDAL | Drone photos, people in mountains and fields | 8.3 GB, Zenodo |
| AFO | Drone photos, people in the sea | a few GB, Hugging Face |
| COCO 2017 (subset) | Everyday photos, people close to the camera | about 1.5 GB, cocodataset.org |
| SARD (optional) | Search-and-rescue poses | Only if the owner gives a Roboflow link |

Big drone photos are cut into 1,024 px pieces; everything becomes one class, "person". The result (`best.pt`, scores, plots) is pushed to GitHub at the end, into `detector/results/sar_yolo11n/`.

## Rules

- Do not edit project code unless a step fails and the fix is clearly needed; tell the owner what you changed and why.
- Never commit downloaded data, photos, logs or a SARD link (the link contains a private key). Only the script's own results commit goes to GitHub.
- Commit messages: plain, with no extra trailer or credit lines.
- Commands that take longer than a few minutes: run them in the background and check the log; do not block on them.
- If something fails twice the same way, stop and tell the owner the exact `STOP:` line or last error lines.

## Phase 1: get ready (about 10 min, needs the owner for logins)

Run these checks and fix what is missing:

1. `git pull` in the repo folder. The script refuses to run if project files were edited by hand: `git status` must show no modified files.
2. Apple silicon and macOS: `uname -m` must print `arm64`.
3. Python 3.11, 3.12 or 3.13: `python3.12 --version`. If missing: `brew install python@3.12` (Homebrew), or ask the owner to install Python 3.12 from python.org.
4. Free disk at least 50 GB: `df -h .`
5. Git identity: `git config user.name` and `git config user.email` must print something. If not, ask the owner for their GitHub name and email, then `git config --global user.name "..."` and `git config --global user.email "..."`.
6. GitHub login (needed to upload the results at the end): `git push --dry-run` must succeed. If it fails: `brew install gh`, then ask the owner to run `gh auth login` (GitHub.com, HTTPS, log in with a web browser), then `gh auth setup-git`.
7. Ask the owner: "Do you have a Roboflow link for SARD? It is optional." If yes, keep it only in the command line as `SARD_URL="..."`, never in a file.
8. Tell the owner: keep the Mac plugged in, lid open, on the same Wi-Fi for the whole run.

## Phase 2: setup and all data, then stop (about 1–2 h, unattended)

Start in the background, from the repo folder:

```
caffeinate -dims env PREPARE_ONLY=1 bash lab/run_mac.sh
```
(with SARD: `caffeinate -dims env PREPARE_ONLY=1 SARD_URL="<link>" bash lab/run_mac.sh`)

Everything is written to `lab/mac-run.log`. Check it every few minutes with `tail -n 20 lab/mac-run.log` and give the owner a one-line update when a step changes:

| Log line | Step | Time |
|---|---|---|
| `== 0. Checks` | Python, disk, git, GitHub login | seconds |
| `== 1. Python environment` | Installs PyTorch and Ultralytics into `.venv-mac`, runs the tests | 5–10 min |
| `HERIDAL (8.3 GB ...)` | Download, resumes by itself when cut off ("cut off, continuing...") | 15–60 min |
| `AFO ...` | Download | 5–15 min |
| `COCO ...` | Labels, then `COCO train: 500/9000 photos` ... | 10–30 min |
| `preparing the training set` | Cuts and copies all photos into `detector/data/sar` | 15–30 min |
| `== DATA READY` | Prints the size of each set, then stops | |

The script is safe to rerun: finished steps are skipped and downloads continue where they stopped.

## Checkpoint: stop and report to the owner

When the log shows `== DATA READY`, **do not start training.** Tell the owner, in plain words:

1. All data is ready, how long setup took.
2. A small table from `detector/data/sar/summary.json`: for each set, training pictures, check pictures, people.
3. Free disk left (`df -h .`).
4. The plan: 30 rounds, about 8–11 hours, on the Apple GPU, with the Mac kept awake; results upload to GitHub by themselves at the end.
5. Ask: **"Start training now? (yes / fewer rounds / not now)"**. Fewer rounds: 20 rounds take about 6–7 hours.

Wait for the answer.

## Phase 3: training (after the owner says go)

Start in the background:

```
caffeinate -dims bash lab/run_mac.sh
```
(other number of rounds: `caffeinate -dims env EPOCHS=20 bash lab/run_mac.sh`)

It skips setup and data (already done) and goes straight to `== 3. Training`.

Progress:
- One line per finished round in `detector/runs/sar_yolo11n/results.csv` (columns include `epoch`, `metrics/mAP50(B)`). `wc -l` minus 1 = rounds done.
- The live progress bar: `tail -c 3000 lab/mac-run.log | tr '\r' '\n' | tail -n 5` (shows the remaining time for the current round).
- After the first round: tell the owner how long it took and when the whole run should finish. Then report every few rounds: round number, mAP50 (the score; 0 to 1, higher is better), expected finish time.

At the end the script checks the best model on each set, writes `detector/results/sar_yolo11n/metrics.json`, commits that folder and pushes it. The log ends with `== ALL DONE`. Report to the owner: overall mAP50, precision and recall, the score per set (heridal, afo, coco, sard), and that the results are on GitHub. For comparison, published YOLOv8n scores are 0.63–0.71 mAP50 on HERIDAL.

## When something goes wrong

| Problem | What to do |
|---|---|
| A `STOP:` line | It says what is missing (Python, disk, git name, GitHub login, edited files): fix that, rerun the same command |
| Download keeps failing | Check the internet, rerun: it continues |
| Mac very slow, memory pressure, or the run is killed | Rerun with fewer loading helpers: `env WORKERS=4 ...` (default 8). If still killed: `env WORKERS=4 BATCH=8 ...` |
| Error mentioning `MPS` | Tell the owner the last lines; `PYTORCH_ENABLE_MPS_FALLBACK=1` is already set by the script |
| Training stopped part way | Rerunning restarts training from round 1 (data stays). Tell the owner before rerunning |
| Upload failed at the end | Fix the GitHub login (Phase 1 step 6), then `bash lab/push_results.sh sar_yolo11n` |

Other files, if more detail is needed: `lab/run_mac.sh` (the script itself), `detector/README.md` (datasets, training), `docs/00-index.md` (whole project).
