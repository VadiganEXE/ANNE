@echo off
title ANNE - Autonomous Neural Network Extraction
cd /d "%~dp0"

echo ========================================
echo   ANNE - Starting GUI Wizard
echo ========================================
echo.

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo Python is not in PATH.
    echo Please install Python 3.10+ and try again.
    pause
    exit /b 1
)

echo Installing / updating dependencies...
python -m pip install -r requirements.txt --quiet
if %errorlevel% neq 0 (
    echo Failed to install requirements.
    pause
    exit /b 1
)

echo.
echo Launching ANNE...
python main.py

if %errorlevel% neq 0 (
    echo.
    echo Application exited with an error.
    pause
)
