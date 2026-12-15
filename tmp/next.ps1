# Current step (15 Dec): finish the dataset build, then train and upload the results.
# Needs the fixes up to commit f94f1c7 (HERIDAL labels without an image size). Downloads already done are kept.
Set-Location (Split-Path $PSScriptRoot -Parent)
Write-Host "Project: $(Get-Location)" -ForegroundColor Cyan
Write-Host "Code version: $(git log --oneline -1)"
powershell -ExecutionPolicy Bypass -File lab\run_windows_auto.ps1
