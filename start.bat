@echo off
chcp 65001 >nul

echo ============================================
echo  甲骨文阅读顺序预测  -  One-Click Start
echo ============================================
echo.

:: Check PM2
where pm2 >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Installing PM2 globally...
    call npm install -g pm2
    if %errorlevel% neq 0 (
        echo [ERROR] npm not found. Install Node.js first: https://nodejs.org
        pause
        exit /b 1
    )
)

:: Install frontend dependencies if missing
if not exist "frontend\node_modules\" (
    echo [INFO] Installing frontend dependencies...
    cd frontend
    call npm install
    cd ..
)

:: Start services in background
echo [INFO] Starting services...
pm2 start ecosystem.config.js
if %errorlevel% neq 0 (
    echo [ERROR] Failed to start services.
    pause
    exit /b 1
)

timeout /t 3 /nobreak >nul

echo.
echo ============================================
pm2 status
echo ============================================
echo.
echo  Backend:  http://localhost:8000
echo  Frontend: http://localhost:5173
echo  API Docs: http://localhost:8000/docs
echo.
echo  Commands:
echo    pm2 log       - View logs
echo    pm2 stop all  - Stop services
echo    pm2 restart all - Restart services
echo.
pause
