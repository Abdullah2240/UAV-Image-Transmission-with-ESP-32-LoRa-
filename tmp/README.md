# tmp: what to run next on the lab PC

On the lab PC, always the same two lines, from the project folder (e.g. `E:\lora\project`):

```powershell
git pull
powershell -ExecutionPolicy Bypass -File tmp\next.ps1
```

`next.ps1` is replaced with whatever the current step is. It prints what it does and stops with a red `STOP` line when a person has to act.
