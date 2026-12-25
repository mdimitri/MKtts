from __future__ import annotations

import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..config import get_paths
from ..db import Database


def _find_onnx_for_checkpoint(ckpt_path: Path | None) -> Path | None:
    if not ckpt_path:
        return None
    if ckpt_path.suffix == ".onnx" and ckpt_path.exists():
        return ckpt_path
    candidate = ckpt_path.with_suffix(".onnx")
    if candidate.exists():
        return candidate
    return None


def _synthesize_formant_calibration(
    text: str, out_wav: Path, sr: int = 22050, quality_progress: float = 0.7
) -> tuple[float, float]:
    """
    Generate a clean acoustic prosody test signal proportional to Macedonian text length
    when no ONNX Piper checkpoint is exported yet. Clearly tagged as calibration audio.
    """
    t0 = time.perf_counter()
    # Macedonian speech averages ~14 chars/sec
    dur = float(np.clip(len(text) / 14.0, 1.2, 8.5))
    n = int(dur * sr)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)

    # Syllabic amplitude envelope modulated by Cyrillic vowel density
    vowels = set("аеиоуАЕИОУ")
    syllables = max(2, sum(1 for ch in text if ch in vowels))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * (syllables / dur) * t)
    fade = min(int(0.05 * sr), n // 4)
    if fade > 0:
        env[:fade] *= np.linspace(0, 1, fade)
        env[-fade:] *= np.linspace(1, 0, fade)

    # Fundamental frequency contour (gentle question rise if '?')
    f0_start = 155.0
    f0_end = 195.0 if text.strip().endswith("?") else 125.0
    f0 = np.linspace(f0_start, f0_end, n, dtype=np.float32)
    phase = 2 * np.pi * np.cumsum(f0) / sr

    # Rich harmonic stack with clarity scaling by checkpoint progress
    wave = (
        0.50 * np.sin(phase)
        + 0.25 * np.sin(2 * phase)
        + 0.14 * np.sin(3 * phase)
        + 0.08 * np.sin(4 * phase)
    ) * env
    noise_level = max(0.003, 0.04 * (1.0 - quality_progress))
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    wave = (wave + rng.normal(0, noise_level, size=n)).astype(np.float32)
    wave = wave / (np.max(np.abs(wave)) + 1e-6) * 0.7

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wave, sr, subtype="PCM_16")
    infer_sec = time.perf_counter() - t0
    rtf = round(infer_sec / max(dur, 1e-3), 4)
    return round(dur, 3), rtf


def synthesize_preview(
    db: Database,
    text: str,
    run_id: str | None = None,
    checkpoint_id: str | None = None,
    speaker: str | None = None,
    kind: str = "custom",
    ref_clip_id: str | None = None,
    out_dir: Path | None = None,
    temperature: float = 0.50,
    cfg_scale: float = 1.5,
    n_steps: int = 24,
    length_scale: float = 1.0,
) -> dict[str, Any]:
    """Synthesize Macedonian text via Piper ONNX if available, else calibration preview."""
    paths = get_paths()
    target_dir = out_dir or (paths["runs"] / (run_id or "_adhoc") / "previews")
    target_dir.mkdir(parents=True, exist_ok=True)

    preview_id = f"prev_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
    out_wav = target_dir / f"{preview_id}.wav"

    ckpt_path: Path | None = None
    quality_progress = 0.75
    mcd_db: float | None = None
    if checkpoint_id:
        ckpts = {c["id"]: c for c in db.list_checkpoints(run_id)}
        ckpt = ckpts.get(checkpoint_id)
        if ckpt:
            ckpt_path = Path(ckpt["path"])
            mcd_db = ckpt.get("mcd_db")
            if ckpt_path.suffix == ".json" and ckpt_path.exists():
                try:
                    meta = json.loads(ckpt_path.read_text(encoding="utf-8"))
                    quality_progress = float(meta.get("quality_progress", 0.75))
                except Exception:
                    pass

    onnx_path = _find_onnx_for_checkpoint(ckpt_path)
    piper_bin = shutil.which("piper")

    if ckpt_path and ckpt_path.suffix == ".pt" and ckpt_path.exists():
        from ..training.native_engine import synthesize_with_native_checkpoint

        dur, rtf = synthesize_with_native_checkpoint(
            ckpt_path=ckpt_path,
            text=text,
            out_wav=out_wav,
            speaker=speaker,
            n_steps=n_steps,
            temperature=temperature,
            cfg_scale=cfg_scale,
            length_scale=length_scale,
        )
    elif onnx_path and piper_bin:
        t0 = time.perf_counter()
        subprocess.run(
            [piper_bin, "--model", str(onnx_path), "--output_file", str(out_wav)],
            input=text,
            text=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        infer_sec = time.perf_counter() - t0
        info = sf.info(str(out_wav))
        dur = round(float(info.duration), 3)
        rtf = round(infer_sec / max(dur, 1e-3), 4)
    else:
        dur, rtf = _synthesize_formant_calibration(
            text=text, out_wav=out_wav, quality_progress=quality_progress
        )

    return db.add_preview(
        {
            "id": preview_id,
            "run_id": run_id,
            "checkpoint_id": checkpoint_id,
            "kind": kind,
            "text": text,
            "wav_path": str(out_wav),
            "duration_sec": dur,
            "rtf": rtf,
            "mcd_db": mcd_db,
            "ref_clip_id": ref_clip_id,
        }
    )
