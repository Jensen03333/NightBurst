@echo off
setlocal
cd /d "%~dp0"
call run.bat -m boundary serve --port 0 --open
if errorlevel 1 pause
