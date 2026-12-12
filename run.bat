@echo off
setlocal
cd /d "%~dp0"
if not exist ".local\tmp" mkdir ".local\tmp"
set "TEMP=%CD%\.local\tmp"
set "TMP=%TEMP%"
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
set "OMP_NUM_THREADS=1"
set "OPENBLAS_NUM_THREADS=1"
set "UV_CACHE_DIR=%CD%\.local\uv"
set "PIP_CACHE_DIR=%CD%\.local\pip"
set "UV_PYTHON_INSTALL_DIR=%CD%\.local\python"
if /i "%~1"=="setup" goto setup
if not exist ".venv\Scripts\python.exe" (
  echo Missing Python environment. Run run.bat setup first.
  exit /b 1
)
if /i "%~1"=="-m" (
  ".venv\Scripts\python.exe" -B %*
  exit /b
)
if /i "%~1"=="verify" (
  ".venv\Scripts\python.exe" -B tools\verify_results.py
  exit /b
)
if /i "%~1"=="test" (
  ".venv\Scripts\python.exe" -B -m pytest -q -p no:cacheprovider
  exit /b
)
".venv\Scripts\python.exe" -B -m nightburst %*
exit /b
:setup
if not exist ".venv\Scripts\python.exe" (
  uv venv .venv --no-project --python 3.12
  if errorlevel 1 exit /b 1
)
uv pip install --python .venv\Scripts\python.exe --requirement requirements.lock
exit /b
