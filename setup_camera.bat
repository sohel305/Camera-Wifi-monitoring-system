@echo off
echo --- Camera Pipeline Setup (Windows) ---

REM Check if Python is installed
python --version
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not found. Please install Python 3.8+ and add to PATH.
    pause
    exit /b
)

REM Create Virtual Environment
echo [*] Creating virtual environment 'venv_cam'...
python -m venv venv_cam

REM Activate and Install
echo [*] Installing dependencies (opencv, mediapipe, numpy)...
call venv_cam\Scripts\activate
pip install opencv-python mediapipe numpy

echo.
echo [SUCCESS] Setup complete.
echo To run the pipeline:
echo    1. venv_cam\Scripts\activate
echo    2. python camera_pipeline.py
echo.
pause
