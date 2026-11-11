@echo off
cd /d "%~dp0"
echo ========================================
echo  CascadeGuard - Backend + Dashboard
echo ========================================
echo.
echo Starting backend + dashboard on http://127.0.0.1:8000/dashboard
echo (Ctrl+C to stop)
echo.
python demo.py --serve
pause
