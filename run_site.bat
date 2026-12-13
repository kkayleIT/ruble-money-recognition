@echo off
cd /d "%~dp0"
set "PYTHON=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if exist "%PYTHON%" (
    "%PYTHON%" app.py
) else (
    py -3 app.py
)
pause
