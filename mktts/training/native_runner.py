from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from .base import BaseRunner


class NativeFlowRunner(BaseRunner):
    """Pure-PyTorch Flow-Matching TTS (Matcha paradigm) + Pretrained Vocos 24 kHz neural vocoder."""

    architecture = "mkflow"

    def check_environment(self) -> dict[str, Any]:
        has_torch = importlib.util.find_spec("torch") is not None
        has_vocos = importlib.util.find_spec("vocos") is not None
        cuda_ok = False
        torch_ver = ""
        gpu_name = ""
        if has_torch:
            try:
                import torch

                torch_ver = torch.__version__
                cuda_ok = bool(torch.cuda.is_available())
                if cuda_ok:
                    gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                pass
        ready = has_torch and has_vocos and cuda_ok
        if ready:
            msg = f"Ready — PyTorch {torch_ver} CUDA ({gpu_name}) + Vocos 24 kHz"
        elif has_torch and has_vocos:
            msg = f"PyTorch {torch_ver} (CPU only) + Vocos installed"
        else:
            msg = "Install PyTorch CUDA + Vocos to enable native GPU training."
        return {
            "architecture": self.architecture,
            "ready": ready,
            "has_torch": has_torch,
            "cuda_available": cuda_ok,
            "has_engine": has_vocos,
            "message": msg,
        }

    def build_command(
        self, run_dir: Path, config: dict[str, Any], resume_ckpt: Path | None
    ) -> list[str]:
        # Executed in-process via RunManager._execute_native_gpu_training
        return ["in-process", "mkflow"]
