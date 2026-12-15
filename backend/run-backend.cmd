@echo off
set "BACKEND_DIR=%~dp0"
set "YOLO_CONFIG_DIR=%BACKEND_DIR%.yolo_config"
cd /d "%BACKEND_DIR%"
"%BACKEND_DIR%venv\Scripts\python.exe" -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
