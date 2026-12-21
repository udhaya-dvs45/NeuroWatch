@echo off
setlocal

:: ==========================================
:: NeuroWatch & NeuroCar Startup Script
:: Reverted to original dual-server architecture
:: ==========================================

if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

echo [1/3] Terminating any existing NeuroWatch processes...
taskkill /F /IM uvicorn.exe /T 2>nul
taskkill /F /IM python.exe /T 2>nul

echo [2/3] Starting Backend Server (Port 8000)...
cd backend
start "NeuroWatch Backend" uvicorn main:app --host 127.0.0.1 --port 8000 --reload

echo [3/3] Starting Frontend Server (Port 8001)...
cd ..\frontend
start "NeuroWatch Frontend" python -m http.server 8001

echo Waiting for servers to initialize...
timeout /t 5

echo Launching NeuroWatch Portal...
start http://localhost:8001/landing.html

echo.
echo ==========================================
echo NeuroWatch is now running!
echo Backend: http://127.0.0.1:8000
echo Frontend: http://localhost:8001
echo ==========================================
pause
