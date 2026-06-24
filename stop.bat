@echo off
chcp 65001 >nul

echo Stopping all services...
pm2 stop all
pm2 delete all
echo Done.
pause
