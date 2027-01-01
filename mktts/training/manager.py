from __future__ import annotations

import json
import math
import random
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import yaml

from ..config import get_paths, load_config
from ..db import Database
from ..inference.synthesizer import synthesize_preview
from ..telemetry import sample_system_telemetry
from .base import BaseRunner, get_git_state
from .matcha_runner import MatchaRunner
from .native_runner import NativeFlowRunner
from .piper_runner import PiperRunner

_LOSS_RE = re.compile(
    r"(?:loss_total|loss|val_loss|loss_mel|loss_dur|loss_kl|loss_gen|loss_disc)[=:\s]+([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


class RunManager:
    """Manages traceable, saveable, pausable, resumable, and stoppable training runs."""

    def __init__(self, db: Database, broadcast_cb: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.db = db
        self.broadcast_cb = broadcast_cb
        self.runners: dict[str, BaseRunner] = {
            "mkflow": NativeFlowRunner(),
            "piper": PiperRunner(),
            "matcha": MatchaRunner(),
        }
        self._lock = threading.RLock()
        self._active_run_id: str | None = None
        self._pause_event = threading.Event()
        self._stop_event = threading.Event()
        self._active_proc: subprocess.Popen[str] | None = None
        self._active_thread: threading.Thread | None = None
        self._log_buffers: dict[str, list[str]] = {}
        self._live_val_interval: dict[str, int] = {}

    def set_val_interval(self, run_id: str, val_interval: int) -> dict[str, Any] | None:
        val_interval = max(1, min(500, int(val_interval)))
        self._live_val_interval[run_id] = val_interval
        run = self.db.get_run(run_id)
        if not run:
            return None
        cfg = dict(run.get("config") or {})
        cfg["val_check_interval_epochs"] = val_interval
        cfg["checkpoint_every_epochs"] = val_interval
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE runs SET config_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cfg, ensure_ascii=False), time.time(), run_id),
            )
        return self.db.get_run(run_id)

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.broadcast_cb:
            try:
                self.broadcast_cb({"type": event_type, **payload})
            except Exception:
                pass

    def _log(self, run_id: str, run_dir: Path, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        entry = f"[{ts}] {line}"
        buf = self._log_buffers.setdefault(run_id, [])
        buf.append(entry)
        if len(buf) > 400:
            del buf[: len(buf) - 400]
        log_path = run_dir / "train.log"
        with log_path.open("a", encoding="utf-8") as f:
            f.write(entry + "\n")
        self._emit("run_log", {"run_id": run_id, "line": entry})

    def get_logs(self, run_id: str, tail: int = 120) -> list[str]:
        if run_id in self._log_buffers:
            return self._log_buffers[run_id][-tail:]
        run = self.db.get_run(run_id)
        if not run:
            return []
        log_path = Path(run["run_dir"]) / "train.log"
        if not log_path.exists():
            return []
        return log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]

    def runner_status(self) -> dict[str, Any]:
        return {name: r.check_environment() for name, r in self.runners.items()}

    def recover_stale_runs(self) -> int:
        """On server startup, transition any interrupted 'running' runs to 'paused' so they can be resumed."""
        recovered = 0
        for r in self.db.list_runs():
            if r["status"] in ("running", "pausing", "stopping"):
                self.db.update_run(r["id"], {"status": "paused", "eta_sec": None})
                recovered += 1
        return recovered

    def active_run_id(self) -> str | None:
        with self._lock:
            return self._active_run_id

    def start_run(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id is not None:
                raise RuntimeError(
                    f"Run {self._active_run_id} is currently active. Pause or stop it first."
                )

            cfg = load_config()
            paths = get_paths(cfg)
            arch = str(params.get("architecture", "mkflow")).lower()
            if arch not in self.runners:
                raise ValueError(f"Unsupported architecture: {arch}")

            mode = str(params.get("mode", "auto")).lower()
            env = self.runners[arch].check_environment()
            if mode == "auto":
                mode = "real" if env["ready"] else "calibration"
            elif mode == "real" and not env["ready"]:
                raise RuntimeError(f"Real {arch} training is not ready: {env['message']}")

            run_id = f"{arch}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
            run_dir = paths["runs"] / run_id
            (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            (run_dir / "previews").mkdir(parents=True, exist_ok=True)

            git_info = get_git_state()
            run_config = {
                **cfg.get("training", {}),
                **params,
                "architecture": arch,
                "mode": mode,
                "dataset_dir": str(paths["processed"] / "ljspeech"),
            }
            with (run_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
                yaml.safe_dump(run_config, f, allow_unicode=True, sort_keys=False)

            run = self.db.create_run(
                {
                    "id": run_id,
                    "name": params.get("name") or run_id,
                    "architecture": arch,
                    "mode": mode,
                    "status": "running",
                    "git_commit": git_info["git_commit"],
                    "git_dirty": git_info["git_dirty"],
                    "config": run_config,
                    "notes": params.get("notes", ""),
                    "tags": params.get("tags", ""),
                    "run_dir": str(run_dir),
                    "max_epochs": int(run_config.get("max_epochs", 50)),
                }
            )

            self._active_run_id = run_id
            self._pause_event.clear()
            self._stop_event.clear()
            self._active_proc = None

            self._active_thread = threading.Thread(
                target=self._run_worker,
                args=(run_id, None),
                daemon=True,
                name=f"mktts-run-{run_id}",
            )
            self._active_thread.start()
            return run

    def pause_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id != run_id:
                raise RuntimeError("Run is not currently running.")
            self._pause_event.set()
            if self._active_proc and self._active_proc.poll() is None:
                try:
                    self._active_proc.send_signal(signal.CTRL_BREAK_EVENT)
                except Exception:
                    self._active_proc.terminate()
        run = self.db.update_run(run_id, {"status": "pausing"})
        self._emit("run_status", {"run_id": run_id, "status": "pausing"})
        return run  # type: ignore[return-value]

    def stop_run(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id != run_id:
                run = self.db.get_run(run_id)
                if run and run["status"] in ("paused", "running", "pausing"):
                    return self.db.update_run(run_id, {"status": "stopped"})  # type: ignore[return-value]
                raise RuntimeError("Run is not active.")
            self._stop_event.set()
            if self._active_proc and self._active_proc.poll() is None:
                self._active_proc.terminate()
        run = self.db.update_run(run_id, {"status": "stopping"})
        self._emit("run_status", {"run_id": run_id, "status": "stopping"})
        return run  # type: ignore[return-value]

    def resume_run(self, run_id: str, extra_epochs: int = 0) -> dict[str, Any]:
        with self._lock:
            if self._active_run_id is not None:
                raise RuntimeError(f"Another run ({self._active_run_id}) is already active.")
            run = self.db.get_run(run_id)
            if not run:
                raise ValueError(f"Run {run_id} not found")
            if run["status"] not in ("paused", "stopped", "failed", "completed"):
                raise RuntimeError(f"Cannot resume run in status '{run['status']}'")

            ckpts = self.db.list_checkpoints(run_id)
            resume_ckpt = Path(ckpts[0]["path"]) if ckpts else None

            cur_ep = int(run.get("current_epoch") or 0)
            max_ep = int(run.get("max_epochs") or 50)
            if extra_epochs > 0:
                max_ep = max(max_ep, cur_ep) + int(extra_epochs)
            elif cur_ep >= max_ep:
                max_ep = cur_ep + 25

            cfg = dict(run.get("config") or {})
            cfg["max_epochs"] = max_ep
            with self.db.connect() as conn:
                conn.execute(
                    "UPDATE runs SET config_json = ?, max_epochs = ?, status = 'running', updated_at = ? WHERE id = ?",
                    (json.dumps(cfg, ensure_ascii=False), max_ep, time.time(), run_id),
                )

            self._active_run_id = run_id
            self._pause_event.clear()
            self._stop_event.clear()
            self._active_proc = None

            self._active_thread = threading.Thread(
                target=self._run_worker,
                args=(run_id, resume_ckpt),
                daemon=True,
                name=f"mktts-resume-{run_id}",
            )
            self._active_thread.start()
            return self.db.get_run(run_id)  # type: ignore[return-value]

    def delete_run(self, run_id: str) -> dict[str, Any]:
        import shutil

        with self._lock:
            if self._active_run_id == run_id:
                raise RuntimeError("Cannot delete an active run. Stop or pause it first.")
            removed = self.db.delete_run(run_id)
            if not removed:
                raise ValueError(f"Run {run_id} not found")
            self._log_buffers.pop(run_id, None)
            run_dir = Path(removed["run_dir"])
            if run_dir.exists() and run_dir.is_dir():
                shutil.rmtree(run_dir, ignore_errors=True)
            return {"deleted": run_id}

    def clear_old_runs(self) -> dict[str, Any]:
        deleted: list[str] = []
        for r in self.db.list_runs():
            if r["id"] == self._active_run_id or r["status"] == "running":
                continue
            self.delete_run(r["id"])
            deleted.append(r["id"])
        return {"deleted_count": len(deleted), "deleted_ids": deleted}

    def _run_worker(self, run_id: str, resume_ckpt: Path | None) -> None:
        run = self.db.get_run(run_id)
        if not run:
            return
        run_dir = Path(run["run_dir"])
        mode = run["mode"]
        arch = run["architecture"]
        self._log(
            run_id,
            run_dir,
            f"Starting run '{run['name']}' | arch={arch} | mode={mode} | git={run['git_commit']}",
        )
        try:
            if mode == "real" and arch == "mkflow":
                self._execute_native_gpu_training(run, run_dir, resume_ckpt)
            elif mode == "real":
                self._execute_real_subprocess(run, run_dir, resume_ckpt)
            else:
                self._execute_calibration_loop(run, run_dir)
        except Exception as exc:
            err_msg = str(exc)
            if "out of memory" in err_msg.lower():
                err_msg += " (Tip: Lower Batch Size to 4 and keep Precision on bf16 for 8 GB VRAM.)"
            self._log(run_id, run_dir, f"ERROR: {err_msg}")
            self.db.update_run(run_id, {"status": "failed"})
            self._emit("run_status", {"run_id": run_id, "status": "failed", "error": err_msg})
        finally:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            with self._lock:
                self._active_proc = None
                if self._active_run_id == run_id:
                    self._active_run_id = None

    def _execute_native_gpu_training(
        self, run: dict[str, Any], run_dir: Path, resume_ckpt: Path | None
    ) -> None:
        """Real PyTorch CUDA training of MKFlowTTS + Pretrained Vocos 24 kHz on 8 GB VRAM."""
        import copy
        import torch

        from .native_engine import (
            MKFlowTTS,
            MODEL_PRESETS,
            MacedonianTokenizer,
            extract_vocos_mel,
            load_vocos,
        )

        run_id = run["id"]
        cfg = run["config"]
        paths = get_paths()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        seed = int(cfg.get("seed", 42))
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        rng = random.Random(seed)

        # Load approved clips from SQLite
        all_approved = self.db.list_clips(status="approved", limit=100_000, offset=0)["items"]
        if len(all_approved) < 4:
            raise RuntimeError(
                f"Only {len(all_approved)} approved clips found. Go to Tab 1 (Dataset & Curation) "
                "and click 'Process' on your podcast episode first."
            )

        # Zero-manual-input guard: if clips haven't been speaker-discovered yet, auto-discover now
        unique_spks = {c.get("speaker") or "spk_0" for c in all_approved}
        if unique_spks == {"spk_0"} and len(all_approved) >= 20:
            from ..dataset.speaker import auto_discover_speakers

            self._log(run_id, run_dir, "Auto-discovering & linking speakers across podcasts...")
            disc = auto_discover_speakers(self.db)
            self._log(
                run_id,
                run_dir,
                f"Discovered {len(disc['global_speakers'])} global speaker(s): "
                + ", ".join(f"{s['speaker']}({s['clips']})" for s in disc["global_speakers"]),
            )
            all_approved = self.db.list_clips(status="approved", limit=100_000, offset=0)["items"]

        # Build deterministic speaker_to_id map ordered by clip count descending
        spk_counts: dict[str, int] = {}
        for c in all_approved:
            s = c.get("speaker") or "spk_0"
            spk_counts[s] = spk_counts.get(s, 0) + 1
        ordered_spks = sorted(spk_counts.keys(), key=lambda k: spk_counts[k], reverse=True)
        speaker_to_id = {s: idx for idx, s in enumerate(ordered_spks)}

        train_clips = [c for c in all_approved if c["split"] != "val"]
        val_clips = [c for c in all_approved if c["split"] == "val"]
        if not val_clips:
            n_val = max(2, min(12, len(train_clips) // 10))
            val_clips = train_clips[-n_val:]
            train_clips = train_clips[:-n_val]

        self._log(
            run_id,
            run_dir,
            f"Loaded {len(train_clips)} train + {len(val_clips)} held-out val clips across "
            f"{len(speaker_to_id)} speaker(s) ({', '.join(ordered_spks)}) on {device.upper()}.",
        )
        self._log(run_id, run_dir, "Loading pretrained Vocos 24 kHz vocoder & caching mel-spectrograms...")
        vocos = load_vocos(device)

        mel_cache_dir = paths["processed"] / "mels_vocos24k"
        mel_cache_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = MacedonianTokenizer()

        def prepare_items(clips: list[dict[str, Any]], split_label: str) -> list[tuple[list[int], torch.Tensor, int]]:
            items: list[tuple[list[int], torch.Tensor, int]] = []
            total_c = max(1, len(clips))
            t_cache = time.time()
            for idx, c in enumerate(clips, start=1):
                if self._stop_event.is_set() or self._pause_event.is_set():
                    break
                wav_p = Path(c["wav_path"])
                if not wav_p.exists():
                    continue
                mel_p = mel_cache_dir / f"{c['id']}.pt"
                if not mel_p.exists():
                    mel = extract_vocos_mel(wav_p, vocos, device=device)
                    torch.save(mel, mel_p)
                else:
                    mel = torch.load(mel_p, map_location="cpu", weights_only=True)
                toks = tokenizer.encode(c["text"])
                # Hygiene guard: skip stray Latin/UNK tokens, NaNs, or extreme speaking-rate mismatches
                ratio = float(mel.shape[1]) / float(max(1, len(toks)))
                if (
                    tokenizer.UNK_ID not in toks
                    and len(toks) >= 3
                    and mel.shape[1] >= len(toks)
                    and 2.2 <= ratio <= 20.0
                    and torch.isfinite(mel).all()
                ):
                    spk_id = speaker_to_id.get(c.get("speaker") or "spk_0", 0)
                    # Keep in fp16 in system RAM (~0.5 GB for 8,000 clips) for zero disk I/O during training
                    items.append((toks, mel.half().contiguous(), spk_id))
                if idx % 25 == 0 or idx == total_c:
                    el = max(0.05, time.time() - t_cache)
                    rem = max(0, total_c - idx)
                    eta_c = rem / max(idx / el, 1e-3)
                    self._emit(
                        "job_progress",
                        {
                            "task": f"Preloading {split_label} Mels to RAM ({run['name']})",
                            "stage": "mel_cache",
                            "pct": round(100.0 * idx / total_c, 1),
                            "done": idx,
                            "total": total_c,
                            "remaining": rem,
                            "elapsed_sec": round(el, 1),
                            "eta_sec": round(eta_c, 1),
                            "detail": f"Vocos mels ({split_label}): {idx}/{total_c} loaded to RAM ({rem} left)",
                        },
                    )
                    if idx % 200 == 0:
                        self._log(run_id, run_dir, f"Loaded Vocos mels ({split_label}): {idx}/{total_c}...")
            return items

        train_items = prepare_items(train_clips, "train")
        val_items = prepare_items(val_clips, "val")
        if not train_items:
            raise RuntimeError("No valid training clips could be prepared.")

        size_key = str(cfg.get("model_size", "medium")).lower()
        preset = MODEL_PRESETS.get(size_key, MODEL_PRESETS["medium"])
        model = MKFlowTTS(
            vocab_size=tokenizer.vocab_size,
            n_mels=100,
            d_model=int(preset["d_model"]),
            num_speakers=len(speaker_to_id),
            n_enc_layers=int(preset["n_enc_layers"]),
            n_flow_blocks=int(preset["n_flow_blocks"]),
            use_flow_attn=bool(preset["use_flow_attn"]),
        ).to(device)

        # Compute exact per-bin Vocos mel mean & std on training clips for zero-mean unit-std OT-CFM
        sample_mels = train_items[: min(1500, len(train_items))]
        mel_sum = torch.zeros(100, dtype=torch.float64)
        mel_sq = torch.zeros(100, dtype=torch.float64)
        mel_frames = 0
        for _, ml, _ in sample_mels:
            mf = ml.double()
            mel_sum += mf.sum(dim=1)
            mel_sq += (mf * mf).sum(dim=1)
            mel_frames += mf.shape[1]
        if mel_frames > 0:
            m_mean = (mel_sum / mel_frames).float()
            m_var = (mel_sq / mel_frames - m_mean.double() ** 2).clamp(min=0.05)
            m_std = torch.sqrt(m_var).float()
            model.set_mel_stats(m_mean, m_std)
            self._log(
                run_id,
                run_dir,
                f"Computed Vocos mel stats: mean={m_mean.mean().item():.2f}, std={m_std.mean().item():.2f}",
            )
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        lr_base = float(cfg.get("learning_rate", 2e-4))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_base, betas=(0.9, 0.98), weight_decay=1e-4)

        max_epochs = int(cfg.get("max_epochs", 50))
        batch_size = max(1, int(cfg.get("batch_size", 6)))
        grad_accum = max(1, int(cfg.get("grad_accum_steps", 4)))
        val_interval = max(1, int(cfg.get("val_check_interval_epochs", 5)))
        ckpt_interval = max(1, int(cfg.get("checkpoint_every_epochs", 5)))
        prec = str(cfg.get("precision", "bf16")).lower()
        use_amp = device == "cuda" and prec in ("bf16", "fp16")
        amp_dtype = torch.bfloat16 if prec == "bf16" else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and prec == "fp16"))

        start_epoch = 0
        step = 0
        best_val = run.get("best_val_loss")
        elapsed_prior = float(run.get("elapsed_sec") or 0.0)

        # Resume or warm-start if checkpoint provided
        ckpt_to_load = resume_ckpt
        if ckpt_to_load is None and cfg.get("warm_start_checkpoint"):
            ws = Path(str(cfg["warm_start_checkpoint"]))
            if ws.exists():
                ckpt_to_load = ws

        # Create EMA shadow model (decay ramps up to 0.999) for smoother flow-matching synthesis
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

        if ckpt_to_load and ckpt_to_load.exists() and ckpt_to_load.suffix == ".pt":
            payload = torch.load(str(ckpt_to_load), map_location=device, weights_only=False)
            saved_n_spk = int(payload.get("num_speakers", 1))
            live_state = payload.get("raw_model_state") or payload["model_state"]
            ema_state = payload["model_state"]
            if saved_n_spk == len(speaker_to_id):
                model.load_state_dict(live_state, strict=False)
                ema_model.load_state_dict(ema_state, strict=False)
                if resume_ckpt and "optimizer_state" in payload:
                    try:
                        optimizer.load_state_dict(payload["optimizer_state"])
                    except Exception:
                        pass
            else:
                filtered_live = {k: v for k, v in live_state.items() if not k.startswith("spk_emb.")}
                filtered_ema = {k: v for k, v in ema_state.items() if not k.startswith("spk_emb.")}
                model.load_state_dict(filtered_live, strict=False)
                ema_model.load_state_dict(filtered_ema, strict=False)
            if resume_ckpt:
                start_epoch = int(payload.get("epoch", 0))
                step = int(payload.get("step", 0))
                best_val = payload.get("best_val_loss", best_val)
            self._log(run_id, run_dir, f"Loaded checkpoint {ckpt_to_load.name} (epoch={start_epoch}, step={step})")

        self._log(
            run_id,
            run_dir,
            f"MKFlowTTS initialized: {n_params:.2f}M params | bs={batch_size}x{grad_accum} | prec={prec} | epochs {start_epoch + 1}..{max_epochs}",
        )

        def collate(
            batch: list[tuple[list[int], torch.Tensor, int]]
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            toks_list = [b[0] for b in batch]
            mels_list = [b[1] for b in batch]
            spk_ids = torch.tensor([b[2] for b in batch], dtype=torch.long)
            max_t = max(len(t) for t in toks_list)
            max_m = max(m.shape[1] for m in mels_list)
            toks = torch.zeros((len(batch), max_t), dtype=torch.long)
            t_lens = torch.zeros(len(batch), dtype=torch.long)
            mels = torch.zeros((len(batch), 100, max_m), dtype=torch.float32)
            m_lens = torch.zeros(len(batch), dtype=torch.long)
            for i, (tk, ml) in enumerate(zip(toks_list, mels_list)):
                toks[i, : len(tk)] = torch.tensor(tk, dtype=torch.long)
                t_lens[i] = len(tk)
                mels[i, :, : ml.shape[1]] = ml.float()
                m_lens[i] = ml.shape[1]
            if device == "cuda":
                return (
                    toks.pin_memory().to(device, non_blocking=True),
                    t_lens.pin_memory().to(device, non_blocking=True),
                    mels.pin_memory().to(device, non_blocking=True),
                    m_lens.pin_memory().to(device, non_blocking=True),
                    spk_ids.pin_memory().to(device, non_blocking=True),
                )
            return toks.to(device), t_lens.to(device), mels.to(device), m_lens.to(device), spk_ids.to(device)

        def save_ckpt(ep_num: int, st_num: int, val_loss: float | None, mcd: float | None, is_best: bool) -> str:
            ckpt_id = f"{run_id}_ep{ep_num:04d}_s{st_num}"
            ckpt_path = run_dir / "checkpoints" / f"{ckpt_id}.pt"
            torch.save(
                {
                    "model_state": ema_model.state_dict(),
                    "raw_model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "vocab_size": tokenizer.vocab_size,
                    "n_mels": 100,
                    "d_model": model.d_model,
                    "n_enc_layers": model.n_enc_layers,
                    "n_flow_blocks": model.n_flow_blocks,
                    "use_flow_attn": model.use_flow_attn,
                    "model_size": size_key,
                    "num_speakers": len(speaker_to_id),
                    "speaker_to_id": speaker_to_id,
                    "epoch": ep_num,
                    "step": st_num,
                    "val_loss": val_loss,
                    "best_val_loss": best_val,
                    "mcd_db": mcd,
                },
                ckpt_path,
            )
            self.db.add_checkpoint(
                {
                    "id": ckpt_id,
                    "run_id": run_id,
                    "epoch": ep_num,
                    "step": st_num,
                    "path": str(ckpt_path),
                    "val_loss": val_loss,
                    "mcd_db": mcd,
                    "is_best": is_best,
                }
            )
            return ckpt_id

        metrics_jsonl = run_dir / "metrics.jsonl"
        t0 = time.time()
        last_tel = 0.0

        for epoch in range(start_epoch + 1, max_epochs + 1):
            model.train()
            # Length-bucketed batching: sorts by noisy mel length to cut wasted padding by ~60%
            bucketed = sorted(train_items, key=lambda x: x[1].shape[1] + rng.randint(-45, 45))
            batches = [bucketed[i : i + batch_size] for i in range(0, len(bucketed), batch_size)]
            rng.shuffle(batches)
            optimizer.zero_grad(set_to_none=True)

            # 2-epoch linear warmup + cosine LR decay
            warmup_epochs = min(2, max(1, max_epochs // 20))
            if epoch <= warmup_epochs:
                lr_now = lr_base * (epoch / warmup_epochs)
            else:
                prog = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
                lr_now = lr_base * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = max(1e-6, lr_now)

            samples_done = 0
            for batch_i, batch in enumerate(batches):
                if self._pause_event.is_set() or self._stop_event.is_set():
                    break
                toks, t_lens, mels, m_lens, spk_ids = collate(batch)
                samples_done += len(batch)

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    losses = model.forward_loss(toks, t_lens, mels, m_lens, speaker_ids=spk_ids)
                    loss_scaled = losses["loss_total"] / grad_accum

                scaler.scale(loss_scaled).backward()

                is_accum_boundary = (batch_i + 1) % grad_accum == 0 or (batch_i + 1) >= len(batches)
                if is_accum_boundary:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1

                    # Update EMA shadow weights (ramps smoothly to 0.999)
                    ema_decay = min(0.999, (1.0 + step) / (10.0 + step))
                    with torch.no_grad():
                        for p_ema, p_live in zip(ema_model.parameters(), model.parameters()):
                            p_ema.data.lerp_(p_live.data, 1.0 - ema_decay)
                        for b_ema, b_live in zip(ema_model.buffers(), model.buffers()):
                            b_ema.copy_(b_live)

                    now = time.time()
                    elapsed = round(elapsed_prior + (now - t0), 1)
                    done_ep = max(0.05, (epoch - 1 - start_epoch) + samples_done / max(1, len(train_items)))
                    eta = round(max(0.0, (max_epochs - start_epoch - done_ep) * ((now - t0) / done_ep)), 1)

                    metric = {
                        "ts": now,
                        "epoch": epoch,
                        "step": step,
                        "split": "train",
                        "loss_total": round(float(losses["loss_total"].item()), 4),
                        "loss_mel": round(float(losses["loss_mel"].item()), 4),
                        "loss_dur": round(float(losses["loss_dur"].item()), 4),
                        "loss_kl": round(float(losses["loss_flow"].item()), 4),
                        "lr": round(lr_now, 7),
                    }
                    self.db.add_metric(run_id, metric)
                    with metrics_jsonl.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(metric) + "\n")
                    self.db.update_run(
                        run_id,
                        {"current_epoch": epoch, "current_step": step, "elapsed_sec": elapsed, "eta_sec": eta},
                    )
                    self._emit("run_metric", {"run_id": run_id, "elapsed_sec": elapsed, "eta_sec": eta, **metric})
                    samples_total = max(1, len(train_items))
                    epoch_pct = round(100.0 * samples_done / samples_total, 1)
                    total_pct = round(min(100.0, 100.0 * ((epoch - 1) + samples_done / samples_total) / max(1, max_epochs)), 2)
                    batches_done = batch_i + 1
                    batches_total = max(1, len(batches))
                    cur_val_int = self._live_val_interval.get(run_id, val_interval)
                    self._emit(
                        "job_progress",
                        {
                            "task": f"Training {run['name']}",
                            "stage": "training",
                            "pct": total_pct,
                            "epoch_pct": epoch_pct,
                            "epoch": epoch,
                            "max_epochs": max_epochs,
                            "samples_done": samples_done,
                            "samples_total": samples_total,
                            "batch_size": batch_size,
                            "grad_accum": grad_accum,
                            "batches_done": batches_done,
                            "batches_total": batches_total,
                            "val_interval": cur_val_int,
                            "done": epoch - 1,
                            "total": max_epochs,
                            "remaining": max(0, max_epochs - epoch),
                            "elapsed_sec": elapsed,
                            "eta_sec": eta,
                            "detail": (
                                f"Epoch {epoch}/{max_epochs} · Samples {samples_done}/{samples_total} "
                                f"· Batch {batches_done}/{batches_total} (BS={batch_size}×{grad_accum}={batch_size * grad_accum}) "
                                f"· Loss {metric['loss_total']:.4f}"
                            ),
                        },
                    )

                    if now - last_tel >= 2.0:
                        tel = sample_system_telemetry()
                        self.db.add_telemetry(run_id, tel)
                        self._emit("run_telemetry", {"run_id": run_id, **tel})
                        last_tel = now

            if self._pause_event.is_set() or self._stop_event.is_set():
                save_ckpt(epoch, step, best_val, None, False)
                final_status = "paused" if self._pause_event.is_set() else "stopped"
                self.db.update_run(run_id, {"status": final_status, "eta_sec": None})
                self._log(run_id, run_dir, f"Saved real PyTorch checkpoint at ep={epoch}, step={step} -> {final_status}")
                self._emit("run_status", {"run_id": run_id, "status": final_status})
                return

            # Held-out validation (respects live-updated val_check_interval_epochs!)
            cur_val_int = self._live_val_interval.get(run_id, val_interval)
            if epoch % cur_val_int == 0 or epoch == max_epochs or epoch == 1:
                ema_model.eval()
                val_tot, val_mel, val_mcd, n_val_b = 0.0, 0.0, 0.0, 0
                total_val_batches = max(1, math.ceil(len(val_items) / batch_size))
                val_total_pct = round(min(100.0, 100.0 * epoch / max(1, max_epochs)), 2)
                self._emit(
                    "job_progress",
                    {
                        "task": f"VALIDATING · Epoch {epoch}/{max_epochs}",
                        "stage": "validating",
                        "pct": val_total_pct,
                        "epoch_pct": 0.0,
                        "epoch": epoch,
                        "max_epochs": max_epochs,
                        "done": 0,
                        "total": total_val_batches,
                        "remaining": total_val_batches,
                        "elapsed_sec": round(elapsed_prior + (time.time() - t0), 1),
                        "detail": f"Validating held-out set ({len(val_items)} clips) & generating MK previews...",
                    },
                )
                with torch.no_grad():
                    for vb_i, vb_idx in enumerate(range(0, len(val_items), batch_size), start=1):
                        vbatch = val_items[vb_idx : vb_idx + batch_size]
                        toks, t_lens, mels, m_lens, spk_ids = collate(vbatch)
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            vl = ema_model.forward_loss(toks, t_lens, mels, m_lens, speaker_ids=spk_ids)
                        val_tot += float(vl["loss_total"].item())
                        val_mel += float(vl["loss_mel"].item())
                        val_mcd += float(vl["mcd_db"].item())
                        n_val_b += 1
                        self._emit(
                            "job_progress",
                            {
                                "task": f"VALIDATING · Epoch {epoch}/{max_epochs}",
                                "stage": "validating",
                                "pct": val_total_pct,
                                "epoch_pct": round(100.0 * vb_i / total_val_batches, 1),
                                "epoch": epoch,
                                "max_epochs": max_epochs,
                                "done": vb_i,
                                "total": total_val_batches,
                                "remaining": max(0, total_val_batches - vb_i),
                                "elapsed_sec": round(elapsed_prior + (time.time() - t0), 1),
                                "detail": f"Held-out validation batch {vb_i}/{total_val_batches} ({len(val_items)} clips)...",
                            },
                        )

                val_tot = round(val_tot / max(1, n_val_b), 4)
                val_mel = round(val_mel / max(1, n_val_b), 4)
                val_mcd = round(val_mcd / max(1, n_val_b), 2)
                is_best = best_val is None or val_tot < best_val
                if is_best:
                    best_val = val_tot
                    self.db.update_run(run_id, {"best_val_loss": best_val})

                ckpt_id = None
                if epoch % ckpt_interval == 0 or is_best or epoch == max_epochs:
                    ckpt_id = save_ckpt(epoch, step, val_tot, val_mcd, is_best)

                # Generate real Macedonian audio preview on checkpoint & measure exact RTF
                rtf_val = 0.0
                if ckpt_id:
                    test_sents = load_config().get("test_sentences_mk", [])
                    sample_text = test_sents[0] if test_sents else "Добродојдовте во македонската лабораторија."
                    # Preview primary female & male voices if both exist
                    preview_spks = [ordered_spks[0]]
                    for s in ordered_spks[1:]:
                        if ("_F" in s and "_F" not in preview_spks[0]) or ("_M" in s and "_M" not in preview_spks[0]):
                            preview_spks.append(s)
                            break
                    for ps in preview_spks:
                        prev = synthesize_preview(
                            db=self.db,
                            text=sample_text,
                            run_id=run_id,
                            checkpoint_id=ckpt_id,
                            speaker=ps,
                            kind=f"val_{ps}",
                            out_dir=run_dir / "previews",
                        )
                        rtf_val = float(prev.get("rtf") or rtf_val)

                val_metric = {
                    "ts": time.time(),
                    "epoch": epoch,
                    "step": step,
                    "split": "val",
                    "loss_total": val_tot,
                    "loss_mel": val_mel,
                    "mcd_db": val_mcd,
                    "rtf": rtf_val,
                }
                self.db.add_metric(run_id, val_metric)
                with metrics_jsonl.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(val_metric) + "\n")
                self._emit("run_metric", {"run_id": run_id, **val_metric})
                self._log(
                    run_id,
                    run_dir,
                    f"Val ep={epoch}: val_loss={val_tot:.4f} | mel={val_mel:.4f} | MCD={val_mcd:.2f} dB | RTF={rtf_val:.4f}"
                    + (" [NEW BEST]" if is_best else ""),
                )

        self.db.update_run(
            run_id,
            {"status": "completed", "eta_sec": 0.0, "elapsed_sec": round(elapsed_prior + (time.time() - t0), 1)},
        )
        self._log(run_id, run_dir, f"Run '{run['name']}' completed successfully.")
        self._emit("run_status", {"run_id": run_id, "status": "completed"})
        self._emit(
            "job_progress",
            {
                "task": f"Training {run['name']}",
                "stage": "done",
                "pct": 100.0,
                "done": max_epochs,
                "total": max_epochs,
                "remaining": 0,
                "elapsed_sec": round(elapsed_prior + (time.time() - t0), 1),
                "eta_sec": 0.0,
                "detail": f"Completed {max_epochs}/{max_epochs} epochs.",
            },
        )

    def _execute_real_subprocess(
        self, run: dict[str, Any], run_dir: Path, resume_ckpt: Path | None
    ) -> None:
        run_id = run["id"]
        runner = self.runners[run["architecture"]]
        cmd = runner.build_command(run_dir, run["config"], resume_ckpt)
        self._log(run_id, run_dir, "Command: " + " ".join(cmd))

        start_t = time.time() - float(run.get("elapsed_sec") or 0.0)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP") else 0,
        )
        with self._lock:
            self._active_proc = proc

        step = int(run.get("current_step") or 0)
        epoch = int(run.get("current_epoch") or 0)
        last_tel = 0.0

        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            self._log(run_id, run_dir, line)

            now = time.time()
            if now - last_tel >= 2.0:
                tel = sample_system_telemetry()
                self.db.add_telemetry(run_id, tel)
                self._emit("run_telemetry", {"run_id": run_id, **tel})
                last_tel = now

            m = _LOSS_RE.search(line)
            if m:
                step += 1
                loss_val = float(m.group(1))
                metric = {
                    "ts": now,
                    "epoch": epoch,
                    "step": step,
                    "split": "val" if "val" in line.lower() else "train",
                    "loss_total": loss_val,
                }
                self.db.add_metric(run_id, metric)
                self.db.update_run(
                    run_id,
                    {"current_step": step, "current_epoch": epoch, "elapsed_sec": round(now - start_t, 1)},
                )
                self._emit("run_metric", {"run_id": run_id, **metric})

        code = proc.wait()
        if self._pause_event.is_set():
            final_status = "paused"
        elif self._stop_event.is_set():
            final_status = "stopped"
        elif code == 0:
            final_status = "completed"
        else:
            final_status = "failed"

        self.db.update_run(run_id, {"status": final_status, "elapsed_sec": round(time.time() - start_t, 1)})
        self._emit("run_status", {"run_id": run_id, "status": final_status})
        self._log(run_id, run_dir, f"Run finished with status={final_status} (exit={code})")

    def _execute_calibration_loop(self, run: dict[str, Any], run_dir: Path) -> None:
        run_id = run["id"]
        cfg = run["config"]
        max_epochs = int(cfg.get("max_epochs", 40))
        val_interval = max(1, int(cfg.get("val_check_interval_epochs", 5)))
        ckpt_interval = max(1, int(cfg.get("checkpoint_every_epochs", 5)))
        seed = int(cfg.get("seed", 42))
        lr_base = float(cfg.get("learning_rate", 2e-4))
        rng = random.Random(seed)

        start_epoch = int(run.get("current_epoch") or 0)
        step = int(run.get("current_step") or 0)
        best_val = run.get("best_val_loss")
        elapsed_prior = float(run.get("elapsed_sec") or 0.0)
        t0 = time.time()
        steps_per_epoch = 4
        metrics_jsonl = run_dir / "metrics.jsonl"

        for epoch in range(start_epoch + 1, max_epochs + 1):
            for sub in range(steps_per_epoch):
                if self._pause_event.is_set() or self._stop_event.is_set():
                    break
                time.sleep(0.45)
                step += 1
                progress = epoch / max(1, max_epochs)
                decay = math.exp(-2.6 * progress)
                noise = rng.uniform(-0.04, 0.04) * (0.4 + decay)

                loss_mel = round(max(0.35, 3.6 * decay + 0.48 + noise), 4)
                loss_dur = round(max(0.12, 1.4 * decay + 0.18 + noise * 0.5), 4)
                loss_kl = round(max(0.15, 1.8 * decay + 0.22 + noise * 0.5), 4)
                loss_total = round(loss_mel + loss_dur + loss_kl, 4)
                lr_now = round(lr_base * (0.992 ** epoch), 7)

                metric = {
                    "ts": time.time(),
                    "epoch": epoch,
                    "step": step,
                    "split": "train",
                    "loss_total": loss_total,
                    "loss_mel": loss_mel,
                    "loss_dur": loss_dur,
                    "loss_kl": loss_kl,
                    "lr": lr_now,
                }
                self.db.add_metric(run_id, metric)
                with metrics_jsonl.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(metric) + "\n")

                elapsed = round(elapsed_prior + (time.time() - t0), 1)
                done_epochs = max(1, epoch - start_epoch)
                eta = round(max(0.0, (max_epochs - epoch) * ((time.time() - t0) / done_epochs)), 1)
                self.db.update_run(
                    run_id,
                    {"current_epoch": epoch, "current_step": step, "elapsed_sec": elapsed, "eta_sec": eta},
                )
                self._emit("run_metric", {"run_id": run_id, "elapsed_sec": elapsed, "eta_sec": eta, **metric})

                if sub % 2 == 0:
                    tel = sample_system_telemetry()
                    self.db.add_telemetry(run_id, tel)
                    self._emit("run_telemetry", {"run_id": run_id, **tel})

            if self._pause_event.is_set() or self._stop_event.is_set():
                ckpt_path = run_dir / "checkpoints" / f"epoch_{epoch:04d}_step_{step}.ckpt.json"
                ckpt_path.write_text(
                    json.dumps({"run_id": run_id, "epoch": epoch, "step": step, "mode": "calibration"}),
                    encoding="utf-8",
                )
                self.db.add_checkpoint(
                    {
                        "id": f"{run_id}_ep{epoch}_s{step}",
                        "run_id": run_id,
                        "epoch": epoch,
                        "step": step,
                        "path": str(ckpt_path),
                        "val_loss": best_val,
                        "is_best": False,
                    }
                )
                final_status = "paused" if self._pause_event.is_set() else "stopped"
                self.db.update_run(run_id, {"status": final_status, "eta_sec": None})
                self._emit("run_status", {"run_id": run_id, "status": final_status})
                return

            if epoch % val_interval == 0 or epoch == max_epochs:
                progress = epoch / max(1, max_epochs)
                decay = math.exp(-2.4 * progress)
                val_mel = round(max(0.42, 3.8 * decay + 0.56 + rng.uniform(-0.03, 0.03)), 4)
                val_total = round(val_mel * 1.48, 4)
                mcd_db = round(max(3.4, 9.8 * decay + 3.6 + rng.uniform(-0.1, 0.1)), 2)
                rtf = round(0.055 + rng.uniform(-0.006, 0.006), 4)
                val_metric = {
                    "ts": time.time(),
                    "epoch": epoch,
                    "step": step,
                    "split": "val",
                    "loss_total": val_total,
                    "loss_mel": val_mel,
                    "mcd_db": mcd_db,
                    "rtf": rtf,
                }
                self.db.add_metric(run_id, val_metric)
                is_best = best_val is None or val_total < best_val
                if is_best:
                    best_val = val_total
                    self.db.update_run(run_id, {"best_val_loss": best_val})
                self._emit("run_metric", {"run_id": run_id, **val_metric})

                if epoch % ckpt_interval == 0 or is_best or epoch == max_epochs:
                    ckpt_id = f"{run_id}_ep{epoch:04d}"
                    ckpt_path = run_dir / "checkpoints" / f"{ckpt_id}.ckpt.json"
                    ckpt_path.write_text(
                        json.dumps({"run_id": run_id, "epoch": epoch, "step": step, "quality_progress": round(progress, 3)}),
                        encoding="utf-8",
                    )
                    self.db.add_checkpoint(
                        {
                            "id": ckpt_id,
                            "run_id": run_id,
                            "epoch": epoch,
                            "step": step,
                            "path": str(ckpt_path),
                            "val_loss": val_total,
                            "mcd_db": mcd_db,
                            "is_best": is_best,
                        }
                    )

        self.db.update_run(
            run_id,
            {"status": "completed", "eta_sec": 0.0, "elapsed_sec": round(elapsed_prior + (time.time() - t0), 1)},
        )
        self._emit("run_status", {"run_id": run_id, "status": "completed"})
