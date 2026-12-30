@echo off
chcp 65001 >nul
cd /d "%~dp0"

rem Prefer the project venv, then the known working venv, then PATH python.
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist ".venv\Scripts\python.exe" for /d %%D in ("E:\python\*") do if exist "%%D\.venv64\Scripts\python.exe" set "PY=%%D\.venv64\Scripts\python.exe"

echo Interpreter: %PY%
echo.
"%PY%" main.py %*

echo.
echo Finished. Press any key to close.
pause >nul
