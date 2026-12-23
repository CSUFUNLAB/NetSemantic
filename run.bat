@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys; assert sys.version_info >= (3,7)" >nul 2>nul
if errorlevel 1 (
    set "PY=py"
    py -3 -c "import sys; assert sys.version_info >= (3,7)" >nul 2>nul
    if errorlevel 1 goto :nopython
)
"%PY%" -c "import numpy,openpyxl" >nul 2>nul
if errorlevel 1 (
    echo Preparing local dependencies in .venv ...
    if not exist ".venv\Scripts\python.exe" "%PY%" -m venv .venv
    if errorlevel 1 goto :failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :failed
    set "PY=.venv\Scripts\python.exe"
)
"%PY%" -u run.py %*
if errorlevel 1 goto :failed
if "%~1"=="" if not defined NETSEMANTIC_NO_OPEN start "" "outputs\index.html"
popd
exit /b 0
:nopython
echo Python 3.7+ is required. Install Python with "Add to PATH" enabled.
:failed
if not defined NETSEMANTIC_NO_OPEN pause
popd
exit /b 1
