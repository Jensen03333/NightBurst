@echo off
setlocal
cd /d "%~dp0"
call run.bat demo --open --port 0
if errorlevel 1 pause
