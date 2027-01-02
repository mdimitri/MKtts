from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import get_paths, load_config, save_config
from ..dataset.processor import (
    compute_audio_visuals,
    export_ljspeech,
    process_episode,
    scan_input_directory,
)
from ..dataset.speaker import (
    auto_discover_speakers,
    bulk_filter_speaker,
    cluster_speakers,
    match_target_voice,
)
from ..db import Database
from ..inference.synthesizer import synthesize_preview
from ..maika.trainer import MaikaV2Manager
from ..parametric.trainer import ParametricManager
from ..telemetry import sample_system_telemetry
from ..training.base import get_git_state
from ..training.manager import RunManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class WebSocketHub:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast_async(self, data: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        msg = json.dumps(data, ensure_ascii=False)
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def broadcast_threadsafe(self, data: dict[str, Any]) -> None:
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast_async(data), self._loop)


app = FastAPI(title="MKtts Scientific Workstation", version="0.1.0")
db = Database()
hub = WebSocketHub()
_current_progress: dict[str, Any] = {"active": False, "stage": "idle", "pct": 0.0, "detail": "Idle — Ready"}


def _broadcast_with_progress(data: dict[str, Any]) -> None:
    if data.get("type") in ("job_progress", "dataset_progress"):
        stage = data.get("stage", "")
        _current_progress.clear()
        _current_progress.update(
            {
                **data,
                "active": stage not in ("done", "error", "idle", ""),
            }
        )
    hub.broadcast_threadsafe(data)


run_manager = RunManager(db=db, broadcast_cb=_broadcast_with_progress)
parametric_manager = ParametricManager(db=db, broadcast_cb=_broadcast_with_progress)
maika_manager = MaikaV2Manager(db=db, broadcast_cb=_broadcast_with_progress)
_processing_jobs: dict[str, dict[str, Any]] = {}


class ClipUpdate(BaseModel):
    text: str | None = None
    status: str | None = None
    split: str | None = None
    speaker: str | None = None
    reject_reason: str | None = None


class StartRunRequest(BaseModel):
    name: str | None = None
    architecture: str = "mkflow"
    model_size: str = "medium"
    mode: str = "auto"
    precision: str = "bf16"
    batch_size: int = 24
    grad_accum_steps: int = 1
    learning_rate: float = 0.0002
    max_epochs: int = 50
    val_check_interval_epochs: int = 5
    checkpoint_every_epochs: int = 5
    seed: int = 42
    warm_start_checkpoint: str | None = None
    notes: str = ""
    tags: str = ""


class UpdateRunMeta(BaseModel):
    name: str | None = None
    notes: str | None = None
    tags: str | None = None
    val_check_interval_epochs: int | None = None


class SynthesizeRequest(BaseModel):
    text: str
    run_id: str | None = None
    checkpoint_id: str | None = None
    speaker: str | None = None
    kind: str = "custom"
    ref_clip_id: str | None = None
    temperature: float = 0.50
    cfg_scale: float = 1.5
    n_steps: int = 24
    length_scale: float = 1.0


@app.on_event("startup")
async def _on_startup() -> None:
    loop = asyncio.get_running_loop()
    hub.bind_loop(loop)
    # Ensure input/ and other directories exist, recover any interrupted runs, and discover episodes
    get_paths()
    run_manager.recover_stale_runs()
    scan_input_directory(db, include_legacy_dataset=True)

    async def telemetry_loop() -> None:
        while True:
            try:
                tel = await asyncio.to_thread(sample_system_telemetry)
                await hub.broadcast_async(
                    {
                        "type": "system_telemetry",
                        "active_run_id": run_manager.active_run_id(),
                        **tel,
                    }
                )
            except Exception:
                pass
            await asyncio.sleep(1.5)

    asyncio.create_task(telemetry_loop())


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await hub.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(ws)
    except Exception:
        hub.disconnect(ws)


# ---- System & Config ----
@app.get("/api/system")
def api_system() -> dict[str, Any]:
    cfg = load_config()
    paths = get_paths(cfg)
    return {
        "telemetry": sample_system_telemetry(),
        "runners": run_manager.runner_status(),
        "active_run_id": run_manager.active_run_id(),
        "git": get_git_state(),
        "paths": {k: str(v) for k, v in paths.items()},
        "test_sentences_mk": cfg.get("test_sentences_mk", []),
        "progress": _current_progress,
    }


@app.get("/api/progress")
def api_progress() -> dict[str, Any]:
    return _current_progress


@app.get("/api/config")
def api_get_config() -> dict[str, Any]:
    return load_config()


@app.put("/api/config")
def api_save_config(cfg: dict[str, Any]) -> dict[str, Any]:
    save_config(cfg)
    return {"saved": True, "config": cfg}


# ---- Dataset ----
@app.post("/api/dataset/scan")
def api_dataset_scan() -> dict[str, Any]:
    episodes = scan_input_directory(db, include_legacy_dataset=True)
    return {"episodes": episodes, "count": len(episodes)}


@app.get("/api/dataset/episodes")
def api_dataset_episodes() -> dict[str, Any]:
    return {"episodes": db.list_episodes(), "jobs": _processing_jobs}


@app.post("/api/dataset/episodes/{episode_id}/process")
def api_process_episode(episode_id: str) -> dict[str, Any]:
    if episode_id in _processing_jobs and _processing_jobs[episode_id].get("stage") not in ("done", "error"):
        return {"status": "already_running", "job": _processing_jobs[episode_id]}

    _processing_jobs[episode_id] = {"episode_id": episode_id, "stage": "queued", "pct": 0, "detail": "Queued..."}

    def _worker() -> None:
        def _cb(info: dict[str, Any]) -> None:
            _processing_jobs[episode_id] = info
            _broadcast_with_progress({"type": "dataset_progress", "task": "Episode Processing", **info})

        try:
            res = process_episode(db, episode_id, progress_cb=_cb)
            _processing_jobs[episode_id] = {"episode_id": episode_id, "stage": "done", "pct": 100, **res}
            _broadcast_with_progress(
                {
                    "type": "dataset_progress",
                    "task": "Episode Processing",
                    "detail": f"Done: {res['approved_clips']}/{res['total_clips']} clips approved.",
                    **_processing_jobs[episode_id],
                }
            )
        except Exception as exc:
            _processing_jobs[episode_id] = {
                "episode_id": episode_id,
                "stage": "error",
                "pct": 0,
                "detail": str(exc),
            }
            _broadcast_with_progress({"type": "dataset_progress", "task": "Episode Processing", **_processing_jobs[episode_id]})

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "started", "episode_id": episode_id}


@app.get("/api/dataset/stats")
def api_dataset_stats() -> dict[str, Any]:
    return db.dataset_stats()


@app.get("/api/dataset/clips")
def api_list_clips(
    status: str = "all",
    split: str = "all",
    speaker: str = "all",
    episode_id: str = "all",
    search: str = "",
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    return db.list_clips(
        status=status,
        split=split,
        speaker=speaker,
        episode_id=episode_id,
        search=search or None,
        limit=limit,
        offset=offset,
    )


@app.patch("/api/dataset/clips/{clip_id}")
def api_update_clip(clip_id: str, payload: ClipUpdate) -> dict[str, Any]:
    updated = db.update_clip(clip_id, payload.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Clip not found")
    return updated


@app.get("/api/dataset/clips/{clip_id}/audio")
def api_clip_audio(clip_id: str) -> FileResponse:
    clip = db.get_clip(clip_id)
    if not clip or not Path(clip["wav_path"]).exists():
        raise HTTPException(status_code=404, detail="Clip audio not found")
    return FileResponse(clip["wav_path"], media_type="audio/wav")


@app.get("/api/dataset/clips/{clip_id}/visuals")
def api_clip_visuals(clip_id: str) -> dict[str, Any]:
    clip = db.get_clip(clip_id)
    if not clip or not Path(clip["wav_path"]).exists():
        raise HTTPException(status_code=404, detail="Clip audio not found")
    return compute_audio_visuals(Path(clip["wav_path"]))


@app.post("/api/dataset/export")
def api_dataset_export() -> dict[str, Any]:
    return export_ljspeech(db)


@app.post("/api/dataset/process-all")
def api_process_all_pending(force: bool = False) -> dict[str, Any]:
    # Always scan input/ first so newly dropped podcasts are discovered automatically
    scan_input_directory(db, include_legacy_dataset=True)
    pending = [
        e for e in db.list_episodes()
        if e.get("caption_path") and (force or e.get("status") != "processed")
    ]
    if not pending:
        return {"status": "nothing_pending", "queued": 0}

    def _batch_worker() -> None:
        total = len(pending)
        for i, ep in enumerate(pending, start=1):
            ep_id = ep["id"]

            def _cb(info: dict[str, Any], idx: int = i, name: str = ep["filename"]) -> None:
                ep_stage_pct = round(float(info.get("pct", 0)), 1)
                overall_pct = round(((idx - 1) + ep_stage_pct / 100.0) / max(1, total) * 80.0, 1)
                payload = {
                    **info,
                    "task": f"Batch Processing ({idx}/{total} episodes)",
                    "pct": overall_pct,
                    "epoch_pct": ep_stage_pct,
                    "done": idx - 1,
                    "total": total,
                    "remaining": total - idx + 1,
                    "detail": f"Episode {idx}/{total} ({total - idx} left) · {name[:42]}: {info.get('detail', '')}",
                }
                _processing_jobs[ep_id] = payload
                _broadcast_with_progress({"type": "dataset_progress", **payload})

            try:
                res = process_episode(db, ep_id, progress_cb=_cb)
                _processing_jobs[ep_id] = {"episode_id": ep_id, "stage": "done", "pct": round(80.0 * i / total, 1), **res}
            except Exception as exc:
                _processing_jobs[ep_id] = {
                    "episode_id": ep_id,
                    "stage": "error",
                    "pct": 0,
                    "detail": f"[{i}/{total}] {exc}",
                }
                _broadcast_with_progress({"type": "dataset_progress", **_processing_jobs[ep_id]})

        # Automatically discover & link speakers across all episodes when batch finishes
        try:
            def _spk_cb(p: dict[str, Any]) -> None:
                p_scaled = {**p, "pct": round(80.0 + 0.2 * float(p.get("pct", 0)), 1)}
                _broadcast_with_progress({"type": "job_progress", **p_scaled})

            disc = auto_discover_speakers(db, progress_cb=_spk_cb)
            spk_str = ", ".join(
                f"{s['speaker']} ({s['episodes_count']}ep, {s['clips']})"
                for s in disc["global_speakers"]
            )
            _broadcast_with_progress(
                {
                    "type": "dataset_progress",
                    "task": "Batch Processing + Speaker Discovery",
                    "episode_id": "_all",
                    "stage": "done",
                    "pct": 100.0,
                    "done": total,
                    "total": total,
                    "remaining": 0,
                    "detail": f"All {total} episodes processed! Found {len(disc['global_speakers'])} speaker(s): {spk_str}",
                }
            )
        except Exception as exc:
            _broadcast_with_progress({"type": "dataset_progress", "stage": "error", "pct": 0, "detail": str(exc)})

    threading.Thread(target=_batch_worker, daemon=True).start()
    return {"status": "started", "queued": len(pending)}


@app.post("/api/dataset/auto-discover-speakers")
def api_auto_discover_speakers(
    max_per_episode: int = 3,
    merge_threshold: float | None = None,
) -> dict[str, Any]:
    def _worker() -> None:
        try:
            res = auto_discover_speakers(
                db,
                max_speakers_per_episode=max(1, min(6, max_per_episode)),
                cross_episode_merge_threshold=merge_threshold,
                progress_cb=lambda p: _broadcast_with_progress({"type": "job_progress", **p}),
            )
            spk_str = ", ".join(f"{s['speaker']} ({s['episodes_count']}ep)" for s in res["global_speakers"])
            _broadcast_with_progress(
                {
                    "type": "dataset_progress",
                    "task": "Speaker Discovery (ECAPA-TDNN)",
                    "stage": "done",
                    "pct": 100.0,
                    "detail": f"Done ({res['engine']}): {len(res['global_speakers'])} speaker(s) — {spk_str}",
                }
            )
        except Exception as exc:
            _broadcast_with_progress(
                {"type": "job_progress", "task": "Speaker Discovery", "stage": "error", "pct": 0.0, "detail": str(exc)}
            )

    threading.Thread(target=_worker, daemon=True).start()
    return {"status": "started"}


@app.post("/api/dataset/cluster-speakers")
def api_cluster_speakers(n_speakers: int = 2) -> dict[str, Any]:
    n_speakers = max(2, min(8, n_speakers))
    return cluster_speakers(db, n_speakers=n_speakers)


@app.post("/api/dataset/keep-speaker")
def api_keep_speaker(speaker: str = "spk_0") -> dict[str, Any]:
    return bulk_filter_speaker(db, keep_speaker=speaker)


@app.post("/api/dataset/match-voice/{clip_id}")
def api_match_voice(clip_id: str, threshold: float = 0.92) -> dict[str, Any]:
    try:
        return match_target_voice(db, reference_clip_id=clip_id, threshold=threshold)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---- Training Runs ----
@app.get("/api/runs")
def api_list_runs() -> dict[str, Any]:
    return {"runs": db.list_runs(), "active_run_id": run_manager.active_run_id()}


@app.post("/api/runs")
def api_start_run(req: StartRunRequest) -> dict[str, Any]:
    try:
        return run_manager.start_run(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}")
def api_get_run(run_id: str) -> dict[str, Any]:
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    return {
        "run": run,
        "metrics": db.get_run_metrics(run_id),
        "telemetry": db.get_run_telemetry(run_id),
        "checkpoints": db.list_checkpoints(run_id),
        "previews": db.list_previews(run_id),
        "logs": run_manager.get_logs(run_id),
    }


@app.patch("/api/runs/{run_id}")
def api_update_run(run_id: str, payload: UpdateRunMeta) -> dict[str, Any]:
    data = payload.model_dump(exclude_none=True)
    val_int = data.pop("val_check_interval_epochs", None)
    updated = db.update_run(run_id, data) if data else db.get_run(run_id)
    if val_int is not None:
        updated = run_manager.set_val_interval(run_id, val_int)
    if not updated:
        raise HTTPException(status_code=404, detail="Run not found")
    return updated


@app.post("/api/runs/{run_id}/pause")
def api_pause_run(run_id: str) -> dict[str, Any]:
    try:
        return run_manager.pause_run(run_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/resume")
def api_resume_run(run_id: str, extra_epochs: int = 0) -> dict[str, Any]:
    try:
        return run_manager.resume_run(run_id, extra_epochs=extra_epochs)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/runs/{run_id}")
def api_delete_run(run_id: str) -> dict[str, Any]:
    try:
        return run_manager.delete_run(run_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/runs")
def api_clear_runs() -> dict[str, Any]:
    try:
        return run_manager.clear_old_runs()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/stop")
def api_stop_run(run_id: str) -> dict[str, Any]:
    try:
        return run_manager.stop_run(run_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}/report")
def api_run_report(run_id: str) -> JSONResponse:
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Run not found")
    report = {
        "run": run,
        "dataset_stats": db.dataset_stats(),
        "metrics": db.get_run_metrics(run_id),
        "checkpoints": db.list_checkpoints(run_id),
        "telemetry_summary": db.get_run_telemetry(run_id, limit=500),
    }
    return JSONResponse(
        content=report,
        headers={"Content-Disposition": f'attachment; filename="{run_id}_report.json"'},
    )


# ---- Macedonian Quality Tester & Validation Lab ----
@app.post("/api/tester/synthesize")
def api_tester_synthesize(req: SynthesizeRequest) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return synthesize_preview(
        db=db,
        text=req.text.strip(),
        run_id=req.run_id,
        checkpoint_id=req.checkpoint_id,
        speaker=req.speaker,
        kind=req.kind,
        ref_clip_id=req.ref_clip_id,
        temperature=req.temperature,
        cfg_scale=req.cfg_scale,
        n_steps=req.n_steps,
        length_scale=req.length_scale,
    )


@app.get("/api/tester/checkpoint-speakers/{checkpoint_id}")
def api_checkpoint_speakers(checkpoint_id: str) -> dict[str, Any]:
    ckpts = {c["id"]: c for c in db.list_checkpoints()}
    ckpt = ckpts.get(checkpoint_id)
    spk_names = ["spk_0"]
    if ckpt:
        p = Path(ckpt["path"])
        if p.suffix == ".pt" and p.exists():
            try:
                import torch

                payload = torch.load(str(p), map_location="cpu", weights_only=False)
                spk_map = payload.get("speaker_to_id") or {"spk_0": 0}
                spk_names = list(spk_map.keys())
            except Exception:
                pass

    # Look up approved training sample counts per speaker and sort descending by sample count
    counts_by_spk: dict[str, int] = {}
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT speaker, COUNT(*) AS cnt FROM clips WHERE status = 'approved' GROUP BY speaker"
        ).fetchall()
        for row in rows:
            counts_by_spk[row["speaker"]] = int(row["cnt"])

    items = [
        {"speaker": s, "count": counts_by_spk.get(s, 0), "_orig_idx": i}
        for i, s in enumerate(spk_names)
    ]
    items.sort(key=lambda x: (-x["count"], x["_orig_idx"]))
    cleaned: list[dict[str, Any]] = []

    # Prepend synthetic Generic Male/Female centroids & Random NPC voice blends (zero retraining!)
    m_cnt = sum(1 for s in spk_names if s.endswith("_M"))
    f_cnt = sum(1 for s in spk_names if s.endswith("_F"))
    if m_cnt >= 2:
        cleaned.append({"speaker": "__GENERIC_M__", "label": f"★ Generic Male (avg of {m_cnt} voices)"})
        cleaned.append({"speaker": "__RANDOM_M__", "label": f"🎲 Random Male NPC (blend of {m_cnt})"})
    if f_cnt >= 2:
        cleaned.append({"speaker": "__GENERIC_F__", "label": f"★ Generic Female (avg of {f_cnt} voices)"})
        cleaned.append({"speaker": "__RANDOM_F__", "label": f"🎲 Random Female NPC (blend of {f_cnt})"})

    for x in items:
        cleaned.append({"speaker": x["speaker"], "count": x["count"]})
    return {"speakers": [x["speaker"] for x in cleaned], "speaker_details": cleaned}


@app.get("/api/tester/previews")
def api_tester_previews(run_id: str | None = None) -> dict[str, Any]:
    return {"previews": db.list_previews(run_id=run_id), "checkpoints": db.list_checkpoints(run_id=run_id)}


@app.get("/api/tester/previews/{preview_id}/audio")
def api_preview_audio(preview_id: str) -> FileResponse:
    previews = {p["id"]: p for p in db.list_previews(limit=500)}
    p = previews.get(preview_id)
    if not p or not Path(p["wav_path"]).exists():
        raise HTTPException(status_code=404, detail="Preview audio not found")
    return FileResponse(p["wav_path"], media_type="audio/wav")


@app.get("/api/tester/previews/{preview_id}/visuals")
def api_preview_visuals(preview_id: str) -> dict[str, Any]:
    previews = {p["id"]: p for p in db.list_previews(limit=500)}
    p = previews.get(preview_id)
    if not p or not Path(p["wav_path"]).exists():
        raise HTTPException(status_code=404, detail="Preview audio not found")
    return compute_audio_visuals(Path(p["wav_path"]))


# ---- RHVoice/FEEIT-Style Parametric SPSS Lab (WORLD Vocoder) ----
class ParametricTrainRequest(BaseModel):
    gender: str = "male"
    max_epochs: int = 40
    batch_size: int = 24
    learning_rate: float = 0.001
    target_f0_hz: float | None = None
    max_clips: int = 4000


class ParametricSynthRequest(BaseModel):
    voice_id: str
    text: str
    pitch_shift: float = 1.0
    speed: float = 1.0
    breathiness: float = 1.0


@app.get("/api/parametric/summary")
def api_parametric_summary() -> dict[str, Any]:
    return parametric_manager.get_summary()


@app.post("/api/parametric/train")
def api_parametric_train(req: ParametricTrainRequest) -> dict[str, Any]:
    try:
        return parametric_manager.start_training(
            gender=req.gender,
            max_epochs=req.max_epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            target_f0_hz=req.target_f0_hz,
            max_clips=req.max_clips,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/parametric/stop")
def api_parametric_stop() -> dict[str, Any]:
    return parametric_manager.stop_training()


@app.post("/api/parametric/synthesize")
def api_parametric_synthesize(req: ParametricSynthRequest) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        return parametric_manager.synthesize(
            voice_id=req.voice_id,
            text=req.text.strip(),
            pitch_shift=req.pitch_shift,
            speed=req.speed,
            breathiness=req.breathiness,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/parametric/audio/{preview_id}")
def api_parametric_audio(preview_id: str) -> FileResponse:
    p = parametric_manager.voices_dir() / "previews" / f"{preview_id}.wav"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(str(p), media_type="audio/wav")


# ---- MAIKA v2-Style Single-Pass CPU Neural TTS Lab (FastSpeech2 + Pitch/Intonation + Vocos + ONNX) ----
class MaikaTrainRequest(BaseModel):
    run_name: str | None = None
    max_epochs: int = 200
    batch_size: int = 32
    learning_rate: float = 0.0005
    max_clips: int = 12000
    save_every_epochs: int = 20
    speaker_filter: str = "all"


class MaikaSynthRequest(BaseModel):
    model_id: str
    text: str
    speaker: str | None = None
    speed: float = 1.0
    pitch_semitones: float = 0.0
    intonation_scale: float = 1.0
    energy_scale: float = 1.0


class MaikaOnnxRequest(BaseModel):
    model_id: str


@app.get("/api/maika/summary")
def api_maika_summary() -> dict[str, Any]:
    return maika_manager.get_summary()


@app.get("/api/maika/models/{model_id}/speakers")
def api_maika_model_speakers(model_id: str) -> dict[str, Any]:
    try:
        return maika_manager.get_model_speakers(model_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/maika/train")
def api_maika_train(req: MaikaTrainRequest) -> dict[str, Any]:
    try:
        return maika_manager.start_training(
            run_name=req.run_name,
            max_epochs=req.max_epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            max_clips=req.max_clips,
            save_every_epochs=req.save_every_epochs,
            speaker_filter=req.speaker_filter,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/maika/stop")
def api_maika_stop() -> dict[str, Any]:
    return maika_manager.stop_training()


@app.post("/api/maika/synthesize")
def api_maika_synthesize(req: MaikaSynthRequest) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    try:
        return maika_manager.synthesize(
            model_id=req.model_id,
            text=req.text.strip(),
            speaker=req.speaker,
            speed=req.speed,
            pitch_semitones=req.pitch_semitones,
            intonation_scale=req.intonation_scale,
            energy_scale=req.energy_scale,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/maika/export_onnx")
def api_maika_export_onnx(req: MaikaOnnxRequest) -> dict[str, Any]:
    try:
        return maika_manager.export_onnx(req.model_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/maika/audio/{preview_id}")
def api_maika_audio(preview_id: str) -> FileResponse:
    p = maika_manager.models_dir() / "previews" / f"{preview_id}.wav"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Audio not found")
    return FileResponse(str(p), media_type="audio/wav")


@app.get("/api/maika/onnx/{filename}")
def api_maika_onnx_download(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    p = maika_manager.models_dir() / safe_name
    if not p.exists() or p.suffix != ".onnx":
        raise HTTPException(status_code=404, detail="ONNX file not found")
    return FileResponse(str(p), media_type="application/octet-stream", filename=safe_name)
