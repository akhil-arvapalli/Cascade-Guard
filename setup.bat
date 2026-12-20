@echo off
rem First-time setup. Needs Python 3.10+ and Node 20+. Downloads about 12 GB.
cd /d "%~dp0"
python -m venv .venv || goto :failed
.venv\Scripts\python -m pip install --upgrade pip || goto :failed
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126 || goto :failed
.venv\Scripts\python -m pip install -e ".[models,dev]" || goto :failed
cd dashboard && call npm ci && call npm run build || goto :failed
echo.
echo Setup finished. Start the demo with start_demo.bat
pause
exit /b 0
:failed
echo.
echo Setup stopped because of the error above.
pause
exit /b 1
