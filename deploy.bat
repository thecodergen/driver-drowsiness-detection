@echo off
REM Deploy helper for setting up a fresh Python 3.11 environment
SETLOCAL
IF NOT EXIST "%~dp0requirements.txt" (
    echo Error: requirements.txt not found.
    exit /b 1
)

REM Create venv if missing
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Creating Python 3.11 virtual environment in .venv...
    py -3.11 -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo Failed to create virtual environment. Make sure Python 3.11 is installed.
        exit /b 1
    )
) else (
    echo Virtual environment already exists.
)

echo Activating .venv...
call "%~dp0.venv\Scripts\activate.bat"

if errorlevel 1 (
    echo Failed to activate .venv
    exit /b 1
)

echo Installing dependencies...
pip install --upgrade pip
pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo Dependency installation failed.
    exit /b 1
)

echo
if exist "%~dp0models\eye_model.h5" if exist "%~dp0models\yawn_model.h5" (
    echo Model files found.
) else (
    echo WARNING: Model files missing in models\
    echo Run training scripts if needed: python training\train_eye.py && python training\train_yawn.py
)

echo
if "%1"=="run" (
    echo Starting the application...
    python "%~dp0main.py"
) else (
    echo Deployment setup complete. Run "deploy.bat run" to start the app.
)
ENDLOCAL
