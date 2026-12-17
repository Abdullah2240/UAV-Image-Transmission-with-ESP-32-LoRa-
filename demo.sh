#!/bin/sh
# One-command demo on a Mac or Linux laptop (demo.bat on Windows): checks gateway + Uno, receives over LoRa,
# opens the live picture gallery.   Rehearse without hardware:  ./demo.sh --replay ground/recordings/lab_recording.txt
cd "$(dirname "$0")" || exit 1
for py in sim/.venv/bin/python .venv-mac/bin/python .venv/bin/python; do
  [ -x "$py" ] && exec "$py" ground/demo.py "$@"
done
echo "No Python environment found. First run the setup in docs/SETUP-ANY-LAPTOP.md" >&2
exit 1
