@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

title MKtts - Macedonian TTS Scientific Workstation
set "HOST=127.0.0.1"
set "PORT=8765"
set "URL=http://%HOST%:%PORT%"
set "VENV_DIR=%~dp0.venv"
set "PY_EXE=%VENV_DIR%\Scripts\python.exe"

echo ============================================================
echo   MKtts Scientific Workstation (Trainer / Validator / UI)
echo ============================================================

:: 0. Safe auto-update from GitHub (fast-forward only, never overwrites local edits)
if not defined MKTTS_UPDATED (
    where git >nul 2>&1
    if !errorlevel! equ 0 if exist ".git" (
        echo [0/3] Checking for updates from origin/main ...
        for /f "delims=" %%H in ('git rev-parse --short HEAD 2^>nul') do set "OLD_HEAD=%%H"
        git pull --ff-only origin main >nul 2>&1
        if !errorlevel! equ 0 (
            for /f "delims=" %%H in ('git rev-parse --short HEAD 2^>nul') do set "NEW_HEAD=%%H"
            if not "!OLD_HEAD!"=="!NEW_HEAD!" (
                echo       Updated !OLD_HEAD! -^> !NEW_HEAD!. Reloading run.bat ...
                set "MKTTS_UPDATED=1"
                call "%~f0" %*
                exit /b !errorlevel!
            ) else (
                echo       Already up to date ^(!NEW_HEAD!^).
            )
        ) else (
            echo       Skipped git pull ^(offline or local changes present^).
        )
    )
)

if not exist "input" mkdir "input"
if not exist "processed" mkdir "processed"
if not exist "runs" mkdir "runs"

:: Locate Python 3.12+ or uv
set "SYS_PY="
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "SYS_PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
)

if not exist "%PY_EXE%" (
    echo [1/3] Creating virtual environment in .venv ...
    where uv >nul 2>&1
    if !errorlevel! equ 0 (
        uv venv "%VENV_DIR%" --python 3.12
    ) else if defined SYS_PY (
        "!SYS_PY!" -m venv "%VENV_DIR%"
    ) else (
        python -m venv "%VENV_DIR%"
    )
    if not exist "%PY_EXE%" (
        echo [ERROR] Failed to create .venv. Please install Python 3.12+.
        pause
        exit /b 1
    )
)

:: Check if requirements.txt changed or core dependencies are missing
for /f "delims=" %%R in ('"%PY_EXE%" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest()[:16])" 2^>nul') do set "REQ_HASH=%%R"
set "STAMP_FILE=%VENV_DIR%\.req_hash"
set "OLD_HASH="
if exist "%STAMP_FILE%" set /p OLD_HASH=<"%STAMP_FILE%"
set "NEED_SYNC=0"
if not "!OLD_HASH!"=="!REQ_HASH!" set "NEED_SYNC=1"
"%PY_EXE%" -c "import fastapi, uvicorn, psutil, soundfile, scipy, imageio_ffmpeg, yaml, torch, torchaudio, vocos, speechbrain, numba, requests" >nul 2>&1
if errorlevel 1 set "NEED_SYNC=1"

if "!NEED_SYNC!"=="1" (
    echo [2/3] Installing/syncing MKtts workstation + CUDA training dependencies ...
    where uv >nul 2>&1
    if !errorlevel! equ 0 (
        uv pip install --python "%PY_EXE%" -r requirements.txt
        "%PY_EXE%" -c "import torch, torchaudio" >nul 2>&1 || uv pip install --python "%PY_EXE%" torch torchaudio --index-url https://download.pytorch.org/whl/cu124
        uv pip install --python "%PY_EXE%" vocos hyperpyyaml joblib sentencepiece requests
        uv pip install --python "%PY_EXE%" --no-deps speechbrain
    ) else (
        "%PY_EXE%" -m pip install --upgrade pip
        "%PY_EXE%" -m pip install -r requirements.txt
        "%PY_EXE%" -c "import torch, torchaudio" >nul 2>&1 || "%PY_EXE%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
        "%PY_EXE%" -m pip install vocos hyperpyyaml joblib sentencepiece requests
        "%PY_EXE%" -m pip install --no-deps speechbrain
    )
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
    >"%STAMP_FILE%" echo !REQ_HASH!
) else (
    echo [2/3] Dependencies + CUDA PyTorch + Vocos + SpeechBrain + Numba OK.
)

echo [3/3] Starting MKtts backend + UI at %URL% ...
echo       Opening Chrome... (Press Ctrl+C in this window to stop)

:: Open Chrome slightly delayed so uvicorn is listening
start "" /b cmd /c "timeout /t 2 /nobreak >nul && (start chrome "%URL%" 2>nul || start "" "%URL%")"

"%PY_EXE%" -m uvicorn mktts.server.app:app --host %HOST% --port %PORT% --log-level info
endlocal
