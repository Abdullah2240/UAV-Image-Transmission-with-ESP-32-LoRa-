# tmp: what to run next on the lab PC

On the lab PC, always the same two lines, from the project folder (e.g. `E:\lora\project`):

```powershell
git pull
powershell -ExecutionPolicy Bypass -File tmp\next.ps1
```

`next.ps1` is replaced with whatever the current step is. It prints what it does and stops with a red `STOP` line when a person has to act.

## Linux GPU PC (Ubuntu)

Once, in the folder you made (`Project` here):

```bash
git clone https://github.com/Abdullah2240/UAV-Image-Transmission-with-ESP-32-LoRa-.git Project
cd Project
git config --global user.name "Abdullah2240"
git config --global user.email "<your GitHub email>"
git config --global credential.helper store
```

Every time, inside tmux so it keeps running if the window closes (`tmux new -s train`, leave with Ctrl+B then D, come back with `tmux attach -t train`):

```bash
cd Project
git pull && bash tmp/next.sh
```

The first run asks for the sudo password once (setup) and a GitHub sign-in (user Abdullah2240, a personal access token as the password).
