# MKtts

Real-time **Macedonian (`mk`)** Text-to-Speech model trained on an **8 GB VRAM** GPU using cleaned YouTube podcast datasets.

## Architecture Options
- **Primary:** **Piper (VITS)** — end-to-end text/phoneme-to-waveform, exports to ONNX for fast real-time CPU inference (`RTF < 0.1`). Supports warm-starting from an existing checkpoint or training from scratch.
- **Alternative (from-scratch stability):** **Matcha-TTS + Vocos** — lightweight (~18M params) flow-matching acoustic model paired with a pretrained universal vocoder.

## Project Structure
```text
D:\MKtts\
├── config.yaml        # Pipeline & 8 GB VRAM training configuration
├── yt.txt             # yt-dlp download reference commands
├── docs/
│   └── PLAN.md        # Data cleaning & training roadmap
├── scripts/           # Download, cleaning, alignment & training scripts
├── dataset/           # Raw podcast audio & captions (media gitignored)
├── processed/         # Cleaned LJSpeech-format dataset (gitignored)
└── runs/              # Training checkpoints & ONNX exports (gitignored)
```

## Pipeline Overview
1. **Collect:** Download podcast audio (`.m4a`) and Macedonian captions (`.json3` preferred for word-level timestamps, or `.mk.srt`) into `dataset/`.
2. **Clean & Normalize:** Strip intro/outro music, lightly denoise if needed, convert to 22.05 kHz mono 16-bit WAV.
3. **Diarize (Multi-Speaker Podcasts):** Isolate a single consistent speaker (main host) and discard overlapping speech.
4. **Segment & Verify Transcripts:** Cut on natural pauses (2–10s clips), strip HTML tags from YouTube captions, verify/re-align text against audio, and drop speaking-rate outliers.
5. **Export LJSpeech Dataset:** Generate `processed/wavs/` + `processed/metadata.csv` (`filename|transcript`).
6. **Train & Export:** Train with mixed precision (`fp16`/`bf16`), small batch size + gradient accumulation, then export to ONNX for real-time inference.

See [docs/PLAN.md](docs/PLAN.md) for detailed implementation steps.
