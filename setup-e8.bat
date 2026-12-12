@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  call run.bat setup
  if errorlevel 1 exit /b 1
)
if not exist ".local\tmp" mkdir ".local\tmp"
set "TEMP=%CD%\.local\tmp"
set "TMP=%TEMP%"
set "UV_CACHE_DIR=%CD%\.local\uv"
set "UV_PYTHON_INSTALL_DIR=%CD%\.local\python"
set "PIP_CACHE_DIR=%CD%\.local\pip"
set "UV_HTTP_TIMEOUT=100"
set "UV_LINK_MODE=hardlink"
uv pip install --python .venv\Scripts\python.exe --target .local\torch-cpu --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple --requirement requirements-e8.lock --system-certs
exit /b
