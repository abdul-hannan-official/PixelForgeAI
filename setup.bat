@echo off
setlocal
cd /d "%~dp0"

echo ================================================================
echo  PixelForge AI - Windows Setup (GTX 1050 / CUDA 11.8 compatible)
echo ================================================================
echo.

where py >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python launcher 'py' not found. Install Python 3.12 first.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment .venv ...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo ERROR: Could not create .venv with Python 3.12.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Existing .venv found.
)

echo [2/3] Installing pinned dependencies from requirements.txt ...
".venv\Scripts\python.exe" -m pip install --upgrade pip wheel setuptools
".venv\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
if errorlevel 1 (
    echo ERROR: Dependency installation failed.
    pause
    exit /b 1
)

echo [3/3] Verifying hardware, CUDA, and libraries ...
".venv\Scripts\python.exe" scripts\check_env.py
if errorlevel 1 (
    echo WARNING: Environment check reported issues above.
    pause
    exit /b 1
)

echo.
echo Setup complete! Double-click run.bat to start PixelForge AI.
pause
endlocal
