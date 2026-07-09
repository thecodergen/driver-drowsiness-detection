@echo off
REM Package the project into a ZIP release archive.
SETLOCAL ENABLEDELAYEDEXPANSION
set "ROOT=%~dp0"
set "DIST=%ROOT%dist"
if not exist "%DIST%" mkdir "%DIST%"
powershell -NoProfile -Command "Set-Location -LiteralPath '%ROOT%'; $dest = Join-Path (Get-Location) 'dist'; if (-not (Test-Path $dest)) { New-Item -ItemType Directory -Path $dest | Out-Null }; $name = 'driver-drowsiness-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.zip'; $zip = Join-Path $dest $name; $items = @('main.py','README.md','requirements.txt','requirements_no_tf.txt','deploy.bat','package.bat','models','alarm','training','utils','dataset'); $existing = $items | ForEach-Object { Join-Path (Get-Location) $_ } | Where-Object { Test-Path $_ }; if (-not $existing) { Write-Error 'No packageable files found.'; exit 1 }; Compress-Archive -Path $existing -DestinationPath $zip -Force; Write-Host 'Created package:' $zip"
ENDLOCAL
