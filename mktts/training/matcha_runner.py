from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from .base import BaseRunner


class MatchaRunner(BaseRunner):
    """Matcha-TTS + Vocos pluggable runner for stable from-scratch flow-matching training."""

    architecture = "matcha"

    def check_environment(self) -> dict[str, Any]:
        has_torch = importlib.util.find_spec("torch") is not None
        has_matcha = importlib.util.find_spec("matcha") is not None
        cuda_ok = False
        if has_torch:
            try:
                import torch

                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                pass
        ready = has_torch and has_matcha and cuda_ok
        msg = (
            "Ready (Matcha-TTS + CUDA available)"
            if ready
            else "Matcha-TTS not installed in .venv yet (install `matcha-tts` + `vocos` to run real Matcha training)."
        )
        return {
            "architecture": self.architecture,
            "ready": ready,
            "has_torch": has_torch,
            "cuda_available": cuda_ok,
            "has_engine": has_matcha,
            "message": msg,
        }

    def build_command(
        self, run_dir: Path, config: dict[str, Any], resume_ckpt: Path | None
    ) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "matcha.train",
            f"experiment=mk_custom",
            f"trainer.max_epochs={int(config.get('max_epochs', 200))}",
            f"data.batch_size={int(config.get('batch_size', 6))}",
            f"trainer.accumulate_grad_batches={int(config.get('grad_accum_steps', 4))}",
            f"paths.output_dir={run_dir}",
        ]
        if resume_ckpt and resume_ckpt.exists():
            cmd.append(f"ckpt_path={resume_ckpt}")
        return cmd
