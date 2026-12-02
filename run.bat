@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"
set "SCANSIEVE_EXE=%SCRIPT_DIR%.venv\Scripts\scansieve.exe"
set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"

if exist "%SCANSIEVE_EXE%" (
    "%SCANSIEVE_EXE%" serve --open %*
    exit /b %ERRORLEVEL%
)

if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" -m scansieve.cli serve --open %*
    exit /b %ERRORLEVEL%
)

echo ScanSieve virtual environment not found at "%SCRIPT_DIR%.venv".
echo Run:
echo   python -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -e ".[test]"
exit /b 1
