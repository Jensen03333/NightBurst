@echo off
setlocal
cd /d "%~dp0"
call run.bat -m steady serve --port 0 --open
if errorlevel 1 pause
