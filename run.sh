#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
URL="http://${HOST}:${PORT}"
VENV_DIR="$PWD/.venv"
PY_EXE="$VENV_DIR/bin/python"

echo "============================================================"
echo "  MKtts Scientific Workstation (Linux Installer & Runner)"
echo "============================================================"

# 0. Safe auto-update from GitHub (fast-forward only, never overwrites local edits)
if [ -z "${MKTTS_UPDATED:-}" ] && command -v git >/dev/null 2>&1 && [ -d ".git" ]; then
    echo "[0/3] Checking for updates from origin/main ..."
    OLD_HEAD="$(git rev-parse HEAD 2>/dev/null || true)"
    if git pull --ff-only origin main >/dev/null 2>&1; then
        NEW_HEAD="$(git rev-parse HEAD 2>/dev/null || true)"
        if [ -n "$OLD_HEAD" ] && [ "$OLD_HEAD" != "$NEW_HEAD" ]; then
            echo "      Updated ${OLD_HEAD:0:7} -> ${NEW_HEAD:0:7}. Reloading run.sh ..."
            export MKTTS_UPDATED=1
            exec bash "$0" "$@"
        else
            echo "      Already up to date (${NEW_HEAD:0:7})."
        fi
    else
        echo "      Skipped git pull (offline or local changes present)."
    fi
fi

mkdir -p input processed runs

# 1. Create Python 3.12 virtual environment (prefers uv for fast installs)
if [ ! -x "$PY_EXE" ]; then
    echo "[1/3] Creating virtual environment in .venv ..."
    if command -v uv >/dev/null 2>&1; then
        uv venv "$VENV_DIR" --python 3.12
    elif command -v python3.12 >/dev/null 2>&1; then
        python3.12 -m venv "$VENV_DIR"
    elif command -v python3 >/dev/null 2>&1; then
        python3 -m venv "$VENV_DIR"
    else
        echo "[ERROR] Neither uv nor python3 found. Install Python 3.12+ or uv (https://astral.sh/uv)."
        exit 1
    fi
fi

# 2. Install/sync dependencies (auto-reruns whenever requirements.txt changes after git pull)
REQ_HASH="$("$PY_EXE" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest()[:16])" 2>/dev/null || echo none)"
STAMP_FILE="$VENV_DIR/.req_hash"
NEED_SYNC=0
if [ ! -f "$STAMP_FILE" ] || [ "$(cat "$STAMP_FILE" 2>/dev/null)" != "$REQ_HASH" ]; then
    NEED_SYNC=1
fi
if [ "$NEED_SYNC" -eq 1 ] || ! "$PY_EXE" -c "import fastapi, uvicorn, psutil, soundfile, scipy, imageio_ffmpeg, yaml, torch, torchaudio, vocos, speechbrain, numba, requests" >/dev/null 2>&1; then
    echo "[2/3] Installing/syncing MKtts dependencies ..."
    TORCH_INDEX_ARGS=()
    if command -v nvidia-smi >/dev/null 2>&1; then
        CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' ')"
        CC_MAJOR="${CC%%.*}"
        if [ -n "$CC_MAJOR" ] && [ "$CC_MAJOR" -ge 10 ] 2>/dev/null; then
            echo "      NVIDIA Blackwell+ GPU (sm_${CC}) detected — using PyTorch CUDA 12.8 (cu128)..."
            TORCH_INDEX_ARGS=(--index-url https://download.pytorch.org/whl/cu128)
        else
            echo "      NVIDIA GPU (sm_${CC:-?}) detected — using PyTorch CUDA 12.4 (cu124)..."
            TORCH_INDEX_ARGS=(--index-url https://download.pytorch.org/whl/cu124)
        fi
    else
        echo "      No NVIDIA GPU detected — ensuring CPU PyTorch..."
    fi

    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$PY_EXE" -r requirements.txt
        if ! "$PY_EXE" -c "import torch, torchaudio" >/dev/null 2>&1; then
            uv pip install --python "$PY_EXE" torch torchaudio "${TORCH_INDEX_ARGS[@]}"
        fi
        uv pip install --python "$PY_EXE" vocos hyperpyyaml joblib sentencepiece requests
        uv pip install --python "$PY_EXE" --no-deps speechbrain
    else
        "$PY_EXE" -m pip install --upgrade pip
        "$PY_EXE" -m pip install -r requirements.txt
        if ! "$PY_EXE" -c "import torch, torchaudio" >/dev/null 2>&1; then
            "$PY_EXE" -m pip install torch torchaudio "${TORCH_INDEX_ARGS[@]}"
        fi
        "$PY_EXE" -m pip install vocos hyperpyyaml joblib sentencepiece requests
        "$PY_EXE" -m pip install --no-deps speechbrain
    fi
    printf "%s" "$REQ_HASH" > "$STAMP_FILE"
else
    echo "[2/3] Dependencies + PyTorch + Vocos + SpeechBrain + Numba OK."
fi

# 2b. Verify CUDA kernel actually executes on this GPU (auto-heals Blackwell sm_120 -> cu128)
if command -v nvidia-smi >/dev/null 2>&1; then
    if ! "$PY_EXE" -c "import torch; assert torch.cuda.is_available(); (torch.ones(4, device='cuda') * 2).sum().item()" >/dev/null 2>&1; then
        echo "      [FIX] Current PyTorch wheel lacks a CUDA kernel for this GPU — upgrading to PyTorch CUDA 12.8 (cu128)..."
        if command -v uv >/dev/null 2>&1; then
            uv pip install --python "$PY_EXE" --upgrade --reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
        else
            "$PY_EXE" -m pip install --upgrade --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu128
        fi
    fi
fi

# 3. Auto-pick next free port if $PORT is already in use (great for shared Linux servers)
PORT="$("$PY_EXE" -c "
import socket, sys
host = sys.argv[1]
port = int(sys.argv[2])
for p in range(port, port + 50):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, p))
            print(p)
            sys.exit(0)
        except OSError:
            continue
print(port)
" "$HOST" "$PORT")"
URL="http://${HOST}:${PORT}"

# 4. Launch browser if desktop session is available (safe on headless SSH servers)
echo "[3/3] Starting MKtts backend + UI at ${URL} ..."
if [ -n "${DISPLAY:-}" ] || [ -n "${WAYLAND_DISPLAY:-}" ]; then
    (
        sleep 2
        if command -v google-chrome >/dev/null 2>&1; then
            google-chrome "$URL" >/dev/null 2>&1 &
        elif command -v chromium >/dev/null 2>&1; then
            chromium "$URL" >/dev/null 2>&1 &
        elif command -v chromium-browser >/dev/null 2>&1; then
            chromium-browser "$URL" >/dev/null 2>&1 &
        elif command -v xdg-open >/dev/null 2>&1; then
            xdg-open "$URL" >/dev/null 2>&1 &
        fi
    ) &
else
    echo "      Headless Linux detected — open ${URL} in your browser (or run with HOST=0.0.0.0 ./run.sh)."
fi

exec "$PY_EXE" -m uvicorn mktts.server.app:app --host "$HOST" --port "$PORT" --log-level info
