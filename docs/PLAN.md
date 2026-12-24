# MKtts Project Plan

## Goal
Build a real-time Macedonian (`mk`) single-speaker TTS model trainable on an **8 GB VRAM** PC using 10–20 YouTube podcasts and their captions.

## Key Observations on Current Data
- Raw sample in `dataset/`: `KAKO SI? PODCAST 074` (`.m4a` + `.mk.srt`).
- The `.mk.srt` captions are in **Macedonian Cyrillic with punctuation**, which is great for prosody, **but** they have:
  - HTML `<font ...>` tags that must be stripped.
  - Overlapping rolling cue timestamps (typical of YouTube TTML → SRT conversion).
- **Recommendation:** Prefer downloading `--sub-format json3` (already noted in `yt.txt`) for future episodes, as `json3` preserves exact word-level timing without rolling cue overlaps.

## Why Macedonian Is Favorable
- Macedonian has near-100% phonemic orthography (1 letter ≈ 1 sound), so both **character-level** training (VITS2 / Matcha-TTS) and **phoneme-level** training (`espeak-ng -v mk` in Piper) work cleanly.

## Phases

### Phase 1: Ingestion & Caption Parsing
- [ ] Create a batch download script wrapping `yt-dlp` (audio + `json3`/`srt` subs) from a URL list.
- [ ] Write a subtitle parser that strips HTML tags and reconstructs clean sentence-level segments from `.json3` / `.mk.srt`.

### Phase 2: Audio Cleaning & Single-Speaker Isolation
- [ ] Convert `.m4a` → 22.05 kHz mono 16-bit WAV, loudness-normalized.
- [ ] Run Silero VAD to detect speech boundaries.
- [ ] Run speaker diarization (`pyannote.audio` or `WhisperX`) to isolate the main host and drop overlapping speech/crosstalk.
- [ ] Optional: gentle denoising (DeepFilterNet) if background noise/reverb is present.

### Phase 3: Alignment, Filtering & LJSpeech Export
- [ ] Verify/align transcripts against segmented clips (WhisperX or forced alignment).
- [ ] Filter out clips < 2s or > 10s, music/laughter, and characters-per-second outliers.
- [ ] Export `processed/wavs/` + `processed/metadata.csv`.
- [ ] Spot-check 20–30 random clips by ear.

### Phase 4: Training (8 GB VRAM)
- [ ] Decide based on clean audio yield:
  - **< 8 hours:** Fine-tune an existing Piper checkpoint (e.g., from a Slavic language like `sr`, `bg`, `ru`, or `uk`).
  - **8–20+ hours:** Train Piper (VITS) or Matcha-TTS + Vocos from scratch (or warm-start for faster convergence).
- [ ] Train with `fp16`/`bf16`, `batch_size: 4–8`, `grad_accum_steps: 2–4`.

### Phase 5: Evaluation & Real-Time Export
- [ ] Export trained model to ONNX (Piper) or TorchScript/ONNX (Matcha + Vocos).
- [ ] Benchmark Real-Time Factor (RTF) on CPU and GPU.
