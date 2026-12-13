@echo off
rem One-click demo: checks gateway + Uno, receives over LoRa, opens the live picture gallery.
rem Rehearse without hardware:  demo.bat --replay ground\recordings\lab_recording.txt
cd /d "%~dp0"
"%~dp0sim\.venv\Scripts\python.exe" "%~dp0ground\demo.py" %*
pause
