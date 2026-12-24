from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from .base import BaseRunner


class PiperRunner(BaseRunner):
    """Piper (VITS) runner targeting 8 GB VRAM GPUs with ONNX real-time export."""

    architecture = "piper"

    def check_environment(self) -> dict[str, Any]:
        has_torch = importlib.util.find_spec("torch") is not None
        has_piper_train = importlib.util.find_spec("piper_train") is not None
        cuda_ok = False
        torch_ver = None
        if has_torch:
            try:
                import torch

                torch_ver = torch.__version__
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                pass
        ready = has_torch and has_piper_train and cuda_ok
        if ready:
            msg = f"Ready (PyTorch {torch_ver}, CUDA enabled, piper_train installed)"
        elif has_torch and not has_piper_train:
            msg = (
                f"PyTorch {torch_ver} found, but piper_train is not installed yet. "
                "Use Calibration mode to verify UI/pipeline or install piper_train."
            )
        else:
            msg = (
                "PyTorch CUDA + piper_train not installed in .venv yet. "
                "Calibration mode is ready immediately; install GPU training extras to run real VITS training."
            )
        return {
            "architecture": self.architecture,
            "ready": ready,
            "has_torch": has_torch,
            "cuda_available": cuda_ok,
            "has_engine": has_piper_train,
            "message": msg,
        }

    def build_command(
        self, run_dir: Path, config: dict[str, Any], resume_ckpt: Path | None
    ) -> list[str]:
        dataset_dir = Path(config.get("dataset_dir", "processed/ljspeech"))
        precision_map = {"fp16": "16-mixed", "bf16": "bf16-mixed", "fp32": "32-true"}
        precision = precision_map.get(str(config.get("precision", "bf16")), "16-mixed")
        cmd = [
            sys.executable,
            "-m",
            "piper_train",
            "--dataset-dir",
            str(dataset_dir),
            "--accelerator",
            "gpu",
            "--devices",
            "1",
            "--batch-size",
            str(int(config.get("batch_size", 6))),
            "--accumulate_grad_batches",
            str(int(config.get("grad_accum_steps", 4))),
            "--precision",
            precision,
            "--max_epochs",
            str(int(config.get("max_epochs", 200))),
            "--validation-split",
            str(float(config.get("val_split_ratio", 0.05))),
            "--checkpoint-epochs",
            str(int(config.get("checkpoint_every_epochs", 5))),
            "--default_root_dir",
            str(run_dir),
            "--quality",
            str(config.get("quality", "medium")),
        ]
        if resume_ckpt and resume_ckpt.exists():
            cmd.extend(["--resume_from_checkpoint", str(resume_ckpt)])
        elif config.get("warm_start_checkpoint"):
            cmd.extend(["--resume_from_checkpoint", str(config["warm_start_checkpoint"])])
        return cmd
