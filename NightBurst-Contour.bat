@echo off
setlocal
cd /d "%~dp0"
call run.bat -m contour serve --open --port 0
if errorlevel 1 pause
