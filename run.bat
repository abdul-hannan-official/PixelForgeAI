@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [PixelForge AI] Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)

echo [PixelForge AI] Launching local Studio UI...
".venv\Scripts\python.exe" app.py %*
if errorlevel 1 (
    echo.
    echo [PixelForge AI] Exited with an error. See the message above.
    pause
)
endlocal
