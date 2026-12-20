@echo off
rem Starts the server and opens the demo.
rem   start_demo.bat          real models, live agent (needs the GPU, about 1 minute to load)
rem   start_demo.bat replay   recorded runs only, starts at once, works on any laptop
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
if exist ..\_local\hf_cache set "HF_HOME=%~dp0..\_local\hf_cache"
if exist ..\_local\hf_cache set HF_HUB_OFFLINE=1
set HF_HUB_DISABLE_TELEMETRY=1
set PYTHONIOENCODING=utf-8
if /i "%~1"=="replay" set CASCADEGUARD_CONFIG=configs/light.yaml
echo Starting CascadeGuard. The demo opens in your browser when it is ready.
echo Press Ctrl+C in this window to stop.
start "" /b .venv\Scripts\python -m scripts.open_when_ready
.venv\Scripts\python -m uvicorn api.main:create_app --factory --host 127.0.0.1 --port 8000 --log-level warning
pause
