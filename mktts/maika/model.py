from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..parametric.mk_linguistics import LING_DIM, extract_mk_linguistic_features
from ..training.native_engine import (
    ChannelLayerNorm,
    DurationPredictor,
    MacedonianTokenizer,
    SinusoidalPosEmb,
    _mas_batch_jit,
    length_regulate,
    load_vocos,
)


class VariancePredictor(nn.Module):
    """FastSpeech2 1D-Conv variance predictor for phoneme-level Pitch (log-F0) or Energy."""

    def __init__(self, channels: int = 256, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.norm1 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.norm2 = ChannelLayerNorm(channels)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(channels, 1, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], mask: [B, T] -> [B, T]
        m3 = mask.unsqueeze(1)
        h = x.transpose(1, 2) * m3
        h = self.drop(F.gelu(self.norm1(self.conv1(h)))) * m3
        h = self.drop(F.gelu(self.norm2(self.conv2(h)))) * m3
        return self.proj(h).squeeze(1) * mask


class FFTConvBlock(nn.Module):
    """FastSpeech2 Feed-Forward Transformer block with depthwise Conv1d FFN (fast on CPU!)."""

    def __init__(self, d_model: int = 256, nhead: int = 4, kernel_size: int = 5, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size, padding=pad)
        self.conv2 = nn.Conv1d(d_model * 2, d_model, 1)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T] (1 = valid, 0 = pad)
        key_pad = mask == 0
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_pad, need_weights=False)
        x = (x + self.drop1(attn_out)) * mask.unsqueeze(-1)

        h2 = self.norm2(x).transpose(1, 2)
        h2 = self.conv2(self.drop2(F.gelu(self.conv1(h2)))).transpose(1, 2)
        return (x + self.drop2(h2)) * mask.unsqueeze(-1)


class MelPostNet(nn.Module):
    """5-layer residual 1D-Conv PostNet for crisp high-frequency mel harmonics."""

    def __init__(self, n_mels: int = 100, channels: int = 256, kernel_size: int = 5) -> None:
        super().__init__()
        pad = (kernel_size - 1) // 2
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(n_mels if i == 0 else channels, channels, kernel_size, padding=pad),
                    ChannelLayerNorm(channels),
                    nn.Tanh(),
                    nn.Dropout(0.1),
                )
                for i in range(4)
            ]
        )
        self.out_conv = nn.Conv1d(channels, n_mels, kernel_size, padding=pad)

    def forward(self, mel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mel: [B, 100, T], mask: [B, 1, T]
        h = mel * mask
        for layer in self.convs:
            h = layer(h) * mask
        return self.out_conv(h) * mask


class MelPatchDiscriminator(nn.Module):
    """
    Spectral-normalized 2D PatchGAN Mel Discriminator (training-only, zero CPU inference cost).
    Eliminates L1 mel over-smoothing ("mushiness") by enforcing sharp F0 harmonics & consonant edges.
    """

    def __init__(self) -> None:
        super().__init__()
        sn = nn.utils.spectral_norm
        self.layers = nn.ModuleList(
            [
                sn(nn.Conv2d(1, 32, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
                sn(nn.Conv2d(32, 64, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
                sn(nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
                sn(nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))),
                sn(nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))),
            ]
        )
        self.out_conv = sn(nn.Conv2d(256, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)))

    def forward(self, mel: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # mel: [B, 100, T] -> [B, 1, 100, T]
        h = mel.unsqueeze(1)
        fmaps: list[torch.Tensor] = []
        for conv in self.layers:
            h = F.leaky_relu(conv(h), 0.2)
            fmaps.append(h)
        logits = self.out_conv(h)
        return logits, fmaps


def _interpolate_continuous_f0_batch(f0_frames: torch.Tensor, vuv_frames: torch.Tensor) -> torch.Tensor:
    """
    Linearly interpolate log-F0 across unvoiced gaps per utterance.
    Eliminates unvoiced-phoneme train/inference mismatch and robotic pitch jumps.
    """
    f0_np = f0_frames.detach().float().cpu().numpy()
    vuv_np = vuv_frames.detach().float().cpu().numpy()
    B, T = f0_np.shape
    out = np.zeros_like(f0_np, dtype=np.float32)
    x_all = np.arange(T, dtype=np.float32)
    for b in range(B):
        voiced = vuv_np[b] > 0.5
        if voiced.any():
            idx = np.where(voiced)[0]
            out[b] = np.interp(x_all, idx.astype(np.float32), f0_np[b, idx])
        else:
            out[b] = 5.05  # fallback ~156 Hz
    return torch.from_numpy(out).to(device=f0_frames.device, dtype=f0_frames.dtype)


class MKMaikaV2(nn.Module):
    """
    MAIKA v2-style Single-Pass CPU Neural TTS (FastSpeech2 + Pitch/Intonation/Energy Variance Adaptor + Vocos 24 kHz).
    - Single forward pass (no iterative diffusion loop -> fast real-time CPU synthesis with 0 MB GPU VRAM).
    - Explicit Macedonian antepenultimate stress linguistic features fused with Cyrillic embeddings.
    - Real-time Speed, Pitch (semitones), Intonation Range, and Energy controls.
    - Multi-speaker with norm-matched Generic Male / Generic Female / Random NPC blending.
    """

    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 100,
        d_model: int = 256,
        num_speakers: int = 1,
        n_enc_layers: int = 4,
        n_dec_layers: int = 6,
        nhead: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_mels = n_mels
        self.d_model = d_model
        self.num_speakers = max(1, num_speakers)
        self.n_enc_layers = n_enc_layers
        self.n_dec_layers = n_dec_layers
        self.nhead = nhead

        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.ling_proj = nn.Linear(LING_DIM, d_model)
        self.pos_enc = SinusoidalPosEmb(d_model, max_len=2048)
        self.spk_emb = nn.Embedding(self.num_speakers, d_model)

        self.encoder_blocks = nn.ModuleList(
            [FFTConvBlock(d_model, nhead=nhead, kernel_size=3, dropout=0.1) for _ in range(n_enc_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # Prior mel projection for Numba JIT Monotonic Alignment Search (MAS)
        self.prior_proj = nn.Linear(d_model, n_mels)

        # FastSpeech2 Variance Adaptor: Duration + Pitch (log-F0) + Energy
        self.dur_pred = DurationPredictor(d_model)
        self.pitch_pred = VariancePredictor(d_model, kernel_size=3, dropout=0.1)
        self.energy_pred = VariancePredictor(d_model, kernel_size=3, dropout=0.1)
        self.pitch_emb = nn.Conv1d(1, d_model, kernel_size=3, padding=1)
        self.energy_emb = nn.Conv1d(1, d_model, kernel_size=3, padding=1)

        # Single-pass FastSpeech2 Mel Decoder + PostNet
        self.dec_pos_enc = SinusoidalPosEmb(d_model, max_len=4096)
        self.decoder_blocks = nn.ModuleList(
            [FFTConvBlock(d_model, nhead=nhead, kernel_size=5, dropout=0.1) for _ in range(n_dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(d_model)
        self.mel_proj = nn.Linear(d_model, n_mels)
        self.postnet = MelPostNet(n_mels=n_mels, channels=d_model, kernel_size=5)

        # Per-bin Vocos mel stats + global log-F0 & energy normalization stats (saved in checkpoint!)
        self.register_buffer("mel_mean", torch.zeros(1, n_mels, 1))
        self.register_buffer("mel_std", torch.ones(1, n_mels, 1))
        self.register_buffer("f0_mean", torch.tensor(5.05))   # ~156 Hz in log-Hz
        self.register_buffer("f0_std", torch.tensor(0.35))
        self.register_buffer("eng_mean", torch.tensor(0.0))
        self.register_buffer("eng_std", torch.tensor(1.0))

    def set_norm_stats(
        self,
        mel_mean: torch.Tensor,
        mel_std: torch.Tensor,
        f0_mean: float,
        f0_std: float,
        eng_mean: float,
        eng_std: float,
    ) -> None:
        self.mel_mean.copy_(mel_mean.view(1, self.n_mels, 1).to(self.mel_mean.device))
        self.mel_std.copy_(mel_std.view(1, self.n_mels, 1).clamp(min=0.1).to(self.mel_std.device))
        self.f0_mean.fill_(float(f0_mean))
        self.f0_std.fill_(max(0.05, float(f0_std)))
        self.eng_mean.fill_(float(eng_mean))
        self.eng_std.fill_(max(0.05, float(eng_std)))

    def normalize_mel(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean.to(mel.dtype)) / self.mel_std.to(mel.dtype)

    def denormalize_mel(self, mel_n: torch.Tensor) -> torch.Tensor:
        return mel_n * self.mel_std.to(mel_n.dtype) + self.mel_mean.to(mel_n.dtype)

    def encode_text(
        self,
        tokens: torch.Tensor,
        ling: torch.Tensor,
        text_mask: torch.Tensor,
        spk_e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # tokens: [B, T], ling: [B, T, LING_DIM], spk_e: [B, D]
        x = (self.emb(tokens) + self.ling_proj(ling) + spk_e.unsqueeze(1)) * text_mask.unsqueeze(-1)
        x = self.pos_enc(x) * text_mask.unsqueeze(-1)
        for blk in self.encoder_blocks:
            x = blk(x, text_mask)
        x = self.enc_norm(x) * text_mask.unsqueeze(-1)
        mu_txt = self.prior_proj(x) * text_mask.unsqueeze(-1)
        return x, mu_txt

    def decode_mel(self, h_mel: torch.Tensor, mel_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h_mel: [B, T_mel, D], mel_mask: [B, T_mel]
        h = self.dec_pos_enc(h_mel) * mel_mask.unsqueeze(-1)
        for blk in self.decoder_blocks:
            h = blk(h, mel_mask)
        h = self.dec_norm(h) * mel_mask.unsqueeze(-1)
        mel_before = self.mel_proj(h).transpose(1, 2) * mel_mask.unsqueeze(1)  # [B, 100, T_mel]
        mel_after = mel_before + self.postnet(mel_before, mel_mask.unsqueeze(1))
        return mel_before, mel_after

    def compute_loss(
        self,
        tokens: torch.Tensor,
        ling: torch.Tensor,
        text_lens: torch.Tensor,
        mel: torch.Tensor,
        mel_lens: torch.Tensor,
        f0_frames: torch.Tensor,
        vuv_frames: torch.Tensor,
        eng_frames: torch.Tensor,
        speaker_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, T_txt = tokens.shape
        T_mel = mel.shape[2]
        device = tokens.device

        text_mask = (torch.arange(T_txt, device=device)[None, :] < text_lens[:, None]).float()
        mel_mask = (torch.arange(T_mel, device=device)[None, :] < mel_lens[:, None]).float()
        mel_n = self.normalize_mel(mel)

        spk_e = self.spk_emb(speaker_ids.clamp(0, self.num_speakers - 1))
        enc_out, mu_txt = self.encode_text(tokens, ling, text_mask, spk_e)

        # 1. Numba parallel JIT Monotonic Alignment Search
        with torch.no_grad():
            mu_np = mu_txt.detach().float().cpu().numpy()
            mel_np = mel_n.detach().float().transpose(1, 2).cpu().numpy()
            t_lens_np = text_lens.detach().cpu().numpy().astype(np.int64)
            m_lens_np = mel_lens.detach().cpu().numpy().astype(np.int64)
            attn_np = _mas_batch_jit(mu_np, mel_np, t_lens_np, m_lens_np, self.n_mels)
            attn = torch.from_numpy(attn_np).to(device=device, dtype=enc_out.dtype)  # [B, T_txt, T_mel]
            dur_target = attn.sum(dim=-1)  # [B, T_txt]

            # Continuous log-F0 interpolated across unvoiced gaps (eliminates unvoiced train/inference mismatch!)
            f0_cont = _interpolate_continuous_f0_batch(f0_frames, vuv_frames)
            f0_n = (f0_cont - self.f0_mean.to(f0_frames.dtype)) / self.f0_std.to(f0_frames.dtype)
            eng_n = (eng_frames - self.eng_mean.to(eng_frames.dtype)) / self.eng_std.to(eng_frames.dtype)

            # Pool continuous F0 and energy onto EVERY aligned phoneme span
            f0_ph_target = (attn * f0_n.unsqueeze(1).to(attn.dtype)).sum(dim=-1) / dur_target.clamp(min=1.0)
            f0_ph_target = f0_ph_target * text_mask

            eng_ph_target = (attn * eng_n.unsqueeze(1).to(attn.dtype)).sum(dim=-1) / dur_target.clamp(min=1.0)
            eng_ph_target = eng_ph_target * text_mask

        # 2. Prior alignment loss (keeps MAS sharp and monotonic)
        mu_aligned = torch.bmm(mu_txt.transpose(1, 2), attn)  # [B, 100, T_mel]
        prior_loss = (
            (F.l1_loss(mu_aligned, mel_n, reduction="none") * mel_mask.unsqueeze(1)).sum()
            / (mel_mask.sum() * self.n_mels + 1e-6)
        )

        # 3. Variance Adaptor: Duration + Continuous Pitch + Energy
        var_in = enc_out + spk_e.unsqueeze(1)
        log_dur_pred = self.dur_pred(enc_out.detach() + spk_e.unsqueeze(1), text_mask)
        log_dur_tgt = torch.log1p(dur_target)
        dur_loss = ((log_dur_pred - log_dur_tgt) ** 2 * text_mask).sum() / (text_mask.sum() + 1e-6)

        pitch_pred = self.pitch_pred(var_in, text_mask)
        pitch_loss = (
            (F.l1_loss(pitch_pred, f0_ph_target, reduction="none") * text_mask).sum()
            / (text_mask.sum() + 1e-6)
        )

        eng_pred = self.energy_pred(var_in, text_mask)
        eng_loss = (
            (F.l1_loss(eng_pred, eng_ph_target, reduction="none") * text_mask).sum()
            / (text_mask.sum() + 1e-6)
        )

        # Light scheduled exposure (15% predicted pitch/energy during training) so inference matches training!
        if self.training and torch.rand(1).item() < 0.15:
            p_in = pitch_pred.detach()
            e_in = eng_pred.detach()
        else:
            p_in = f0_ph_target
            e_in = eng_ph_target
        p_emb = self.pitch_emb(p_in.unsqueeze(1)).transpose(1, 2) * text_mask.unsqueeze(-1)
        e_emb = self.energy_emb(e_in.unsqueeze(1)).transpose(1, 2) * text_mask.unsqueeze(-1)
        adapted = (enc_out + p_emb + e_emb + spk_e.unsqueeze(1)) * text_mask.unsqueeze(-1)

        # 4. Length Regulator + Single-Pass Mel Decoder + PostNet
        h_mel = length_regulate(adapted, dur_target.round().clamp(min=0), max_len=T_mel)
        mel_before, mel_after = self.decode_mel(h_mel, mel_mask)

        mel_loss_before = (
            (F.l1_loss(mel_before, mel_n, reduction="none") * mel_mask.unsqueeze(1)).sum()
            / (mel_mask.sum() * self.n_mels + 1e-6)
        )
        mel_loss_after = (
            (F.l1_loss(mel_after, mel_n, reduction="none") * mel_mask.unsqueeze(1)).sum()
            / (mel_mask.sum() * self.n_mels + 1e-6)
        )

        # 5. Frequency-Delta & Time-Delta Sharpness Loss (prevents harmonic smearing & mushy consonants!)
        m3 = mel_mask.unsqueeze(1)
        df_pred = mel_after[:, 1:, :] - mel_after[:, :-1, :]
        df_tgt = mel_n[:, 1:, :] - mel_n[:, :-1, :]
        delta_f_loss = (
            (F.l1_loss(df_pred, df_tgt, reduction="none") * m3).sum()
            / (mel_mask.sum() * (self.n_mels - 1) + 1e-6)
        )
        if T_mel > 1:
            mt = m3[:, :, 1:] * m3[:, :, :-1]
            dt_pred = mel_after[:, :, 1:] - mel_after[:, :, :-1]
            dt_tgt = mel_n[:, :, 1:] - mel_n[:, :, :-1]
            delta_t_loss = (
                (F.l1_loss(dt_pred, dt_tgt, reduction="none") * mt).sum()
                / (mt.sum() * self.n_mels + 1e-6)
            )
        else:
            delta_t_loss = mel_loss_after.new_zeros(())
        delta_loss = 0.5 * delta_f_loss + 0.5 * delta_t_loss

        total = (
            mel_loss_before
            + mel_loss_after
            + 0.6 * delta_loss
            + 0.5 * prior_loss
            + dur_loss
            + 0.4 * pitch_loss
            + 0.25 * eng_loss
        )
        return {
            "loss_total": total,
            "loss_mel": mel_loss_after,
            "loss_delta": delta_loss,
            "loss_prior": prior_loss,
            "loss_dur": dur_loss,
            "loss_pitch": pitch_loss,
            "loss_energy": eng_loss,
            "mel_real_n": mel_n * m3,
            "mel_fake_n": mel_after * m3,
        }

    @torch.no_grad()
    def infer_mel(
        self,
        tokens: torch.Tensor,
        ling: torch.Tensor,
        speaker_id: int = 0,
        speed: float = 1.0,
        pitch_semitones: float = 0.0,
        intonation_scale: float = 1.0,
        energy_scale: float = 1.0,
        spk_emb_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-pass CPU-fast mel generation with MAIKA v2 Speed / Pitch (semitones) / Intonation / Energy controls."""
        device = tokens.device
        text_mask = (tokens != 0).float()
        if spk_emb_override is not None:
            spk_e = spk_emb_override.to(device=device, dtype=self.emb.weight.dtype)
        else:
            spk_t = torch.tensor([speaker_id], device=device, dtype=torch.long).clamp(0, self.num_speakers - 1)
            spk_e = self.spk_emb(spk_t)

        enc_out, _ = self.encode_text(tokens, ling, text_mask, spk_e)
        var_in = enc_out + spk_e.unsqueeze(1)

        # Speed control
        length_scale = 1.0 / max(0.4, min(2.5, float(speed)))
        log_dur = self.dur_pred(enc_out + spk_e.unsqueeze(1), text_mask)
        dur = (torch.expm1(log_dur).clamp(min=1.0) * length_scale).round().clamp(min=1.0) * text_mask

        # Pitch (semitones) + Intonation Range control in normalized log-F0 space
        pitch_n = self.pitch_pred(var_in, text_mask)
        valid = text_mask > 0.5
        if valid.any():
            utt_mean = pitch_n[valid].mean()
            pitch_n = utt_mean + (pitch_n - utt_mean) * float(intonation_scale)
        if abs(float(pitch_semitones)) > 1e-4:
            # 1 semitone = ln(2)/12 in log-Hz
            delta_log_hz = float(pitch_semitones) * (math.log(2.0) / 12.0)
            pitch_n = pitch_n + (delta_log_hz / self.f0_std.clamp(min=0.05))
        pitch_n = pitch_n * text_mask

        # Energy / volume expression control
        eng_n = self.energy_pred(var_in, text_mask) * float(energy_scale) * text_mask

        p_emb = self.pitch_emb(pitch_n.unsqueeze(1)).transpose(1, 2) * text_mask.unsqueeze(-1)
        e_emb = self.energy_emb(eng_n.unsqueeze(1)).transpose(1, 2) * text_mask.unsqueeze(-1)
        adapted = (enc_out + p_emb + e_emb + spk_e.unsqueeze(1)) * text_mask.unsqueeze(-1)

        h_mel = length_regulate(adapted, dur)
        mel_mask = torch.ones((1, h_mel.shape[1]), device=device, dtype=h_mel.dtype)
        _, mel_after = self.decode_mel(h_mel, mel_mask)
        return self.denormalize_mel(mel_after)


def extract_prosody_f0_energy(wav_path: Path, target_mel_frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast CPU extraction of frame-level log-F0, VUV mask, and log-energy aligned to exact Vocos mel frame count.
    Uses pyworld DIO + StoneMask (very fast, ~15ms/clip, releases GIL in ThreadPoolExecutor).
    Returns: (log_f0 [T], vuv [T], log_energy [T]) as float32 arrays.
    """
    import pyworld as pw

    audio, sr = sf.read(str(wav_path), dtype="float64")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    T = max(1, int(target_mel_frames))
    if len(audio) < 400:
        return np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)

    # Vocos 24kHz hop is 256 samples (~10.667 ms). Match frame_period so frame counts align closely.
    frame_period_ms = max(5.0, (len(audio) / float(sr) * 1000.0) / float(T))
    f0_raw, t_axis = pw.dio(audio, sr, f0_floor=65.0, f0_ceil=480.0, frame_period=frame_period_ms)
    f0 = pw.stonemask(audio, f0_raw, t_axis, sr)

    # Compute RMS energy per frame
    hop = max(1, int(len(audio) / T))
    win = max(hop * 2, int(sr * 0.025))
    eng = np.zeros(T, dtype=np.float32)
    for i in range(T):
        c = i * hop
        s0 = max(0, c - win // 2)
        s1 = min(len(audio), s0 + win)
        seg = audio[s0:s1]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-10)) if len(seg) > 0 else 1e-5
        eng[i] = math.log(rms + 1e-5)

    # Resample F0 cleanly to exact length T
    if len(f0) != T:
        x_old = np.linspace(0.0, 1.0, num=len(f0))
        x_new = np.linspace(0.0, 1.0, num=T)
        f0 = np.interp(x_new, x_old, f0)

    vuv = (f0 > 55.0).astype(np.float32)
    log_f0 = np.where(vuv > 0.5, np.log(np.clip(f0, 55.0, 500.0)), 0.0).astype(np.float32)
    return log_f0, vuv, eng


def _build_maika_synthetic_spk(
    model: MKMaikaV2, spk_map: dict[str, int], virtual_key: str, device: str
) -> torch.Tensor:
    suffix = "_M" if virtual_key.endswith("_M__") else "_F"
    ids = [idx for name, idx in spk_map.items() if name.endswith(suffix)]
    if not ids:
        ids = list(spk_map.values()) or [0]
    idx_t = torch.tensor(ids, device=device, dtype=torch.long).clamp(0, model.num_speakers - 1)
    embs = model.spk_emb(idx_t)
    target_norm = embs.norm(dim=-1).mean().clamp(min=1e-4)

    if virtual_key.startswith("__RANDOM_"):
        k_pick = min(len(ids), 4)
        perm = torch.randperm(len(ids), device=device)[:k_pick]
        chosen = embs[perm]
        w = torch.distributions.Exponential(1.0).sample((k_pick,)).to(device)
        w = w / (w.sum() + 1e-8)
        blended = (chosen * w[:, None]).sum(dim=0, keepdim=True)
    else:
        blended = embs.mean(dim=0, keepdim=True)

    return blended / (blended.norm(dim=-1, keepdim=True) + 1e-8) * target_norm


_MAIKA_MODEL_CACHE: dict[str, tuple[float, MKMaikaV2, dict[str, int]]] = {}


def load_maika_cpu(ckpt_path: Path) -> tuple[MKMaikaV2, dict[str, int]]:
    """Load and cache MKMaikaV2 strictly on CPU (0 MB GPU VRAM)."""
    key = str(ckpt_path)
    mtime = ckpt_path.stat().st_mtime
    cached = _MAIKA_MODEL_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]

    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    spk_map: dict[str, int] = payload.get("speaker_to_id") or {"spk_0": 0}
    model = MKMaikaV2(
        vocab_size=int(payload.get("vocab_size", MacedonianTokenizer().vocab_size)),
        n_mels=int(payload.get("n_mels", 100)),
        d_model=int(payload.get("d_model", 256)),
        num_speakers=int(payload.get("num_speakers", max(1, len(spk_map)))),
        n_enc_layers=int(payload.get("n_enc_layers", 4)),
        n_dec_layers=int(payload.get("n_dec_layers", 4)),
        nhead=int(payload.get("nhead", 4)),
    )
    state = {k: v.float() if torch.is_floating_point(v) else v for k, v in payload["model_state"].items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    _MAIKA_MODEL_CACHE[key] = (mtime, model, spk_map)
    return model, spk_map


def synthesize_maika_cpu(
    ckpt_path: Path,
    text: str,
    out_wav: Path,
    speaker: str | None = None,
    speed: float = 1.0,
    pitch_semitones: float = 0.0,
    intonation_scale: float = 1.0,
    energy_scale: float = 1.0,
) -> tuple[float, float, float]:
    """
    100% CPU (0 MB GPU VRAM) MAIKA v2 synthesis.
    Returns: (duration_sec, cpu_rtf, model_size_mb).
    """
    tokenizer = MacedonianTokenizer()
    model, spk_map = load_maika_cpu(ckpt_path)
    vocos = load_vocos(device="cpu")

    spk_override = None
    if speaker in ("__GENERIC_M__", "__GENERIC_F__", "__RANDOM_M__", "__RANDOM_F__"):
        spk_override = _build_maika_synthetic_spk(model, spk_map, speaker, "cpu")
        spk_id = 0
    else:
        spk_id = spk_map.get(speaker, 0) if speaker else 0

    toks, ling = extract_mk_linguistic_features(text, tokenizer)
    tokens_t = torch.tensor([toks], dtype=torch.long)
    ling_t = torch.from_numpy(ling).unsqueeze(0).float()

    t0 = time.perf_counter()
    with torch.no_grad():
        mel = model.infer_mel(
            tokens_t,
            ling_t,
            speaker_id=spk_id,
            speed=speed,
            pitch_semitones=pitch_semitones,
            intonation_scale=intonation_scale,
            energy_scale=energy_scale,
            spk_emb_override=spk_override,
        )
        wav = vocos.decode(mel).squeeze(0).float().cpu().numpy()
    infer_sec = time.perf_counter() - t0

    peak = float(np.max(np.abs(wav)) + 1e-6)
    wav = np.clip(wav / peak * 0.90, -1.0, 1.0)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
    dur = round(len(wav) / 24000.0, 3)
    rtf = round(infer_sec / max(dur, 1e-3), 4)
    size_mb = round(ckpt_path.stat().st_size / (1024**2), 2)
    return dur, rtf, size_mb


class _OnnxMaikaWrapper(nn.Module):
    """ONNX-traceable wrapper for MKMaikaV2 acoustic model (single-pass mel generator)."""

    def __init__(self, model: MKMaikaV2) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        tokens: torch.Tensor,
        ling: torch.Tensor,
        spk_e: torch.Tensor,
        length_scale: torch.Tensor,
        pitch_semitones: torch.Tensor,
        intonation_scale: torch.Tensor,
        energy_scale: torch.Tensor,
    ) -> torch.Tensor:
        text_mask = (tokens != 0).float()
        enc_out, _ = self.model.encode_text(tokens, ling, text_mask, spk_e)
        var_in = enc_out + spk_e.unsqueeze(1)
        log_dur = self.model.dur_pred(enc_out + spk_e.unsqueeze(1), text_mask)
        dur = ((torch.exp(log_dur) - 1.0).clamp(min=1.0) * length_scale).round().clamp(min=1.0) * text_mask

        pitch_n = self.model.pitch_pred(var_in, text_mask)
        utt_mean = (pitch_n * text_mask).sum(dim=1, keepdim=True) / text_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pitch_n = utt_mean + (pitch_n - utt_mean) * intonation_scale
        delta_log_hz = pitch_semitones * (math.log(2.0) / 12.0)
        pitch_n = (pitch_n + delta_log_hz / self.model.f0_std.clamp(min=0.05)) * text_mask

        eng_n = self.model.energy_pred(var_in, text_mask) * energy_scale * text_mask
        p_emb = self.model.pitch_emb(pitch_n.unsqueeze(1)).transpose(1, 2) * text_mask.unsqueeze(-1)
        e_emb = self.model.energy_emb(eng_n.unsqueeze(1)).transpose(1, 2) * text_mask.unsqueeze(-1)
        adapted = (enc_out + p_emb + e_emb + spk_e.unsqueeze(1)) * text_mask.unsqueeze(-1)

        # ONNX-friendly single-batch repeat_interleave
        d0 = dur[0].long().clamp(min=1)
        h_mel = torch.repeat_interleave(adapted[0], d0, dim=0).unsqueeze(0)
        mel_mask = torch.ones((1, h_mel.shape[1]), device=tokens.device, dtype=h_mel.dtype)
        _, mel_after = self.model.decode_mel(h_mel, mel_mask)
        return self.model.denormalize_mel(mel_after)


def export_maika_onnx(ckpt_path: Path, out_onnx: Path) -> dict[str, Any]:
    """Export trained MKMaikaV2 acoustic model to ONNX + speaker embedding table JSON for game/browser integration."""
    import json

    model, spk_map = load_maika_cpu(ckpt_path)
    wrapper = _OnnxMaikaWrapper(model).eval()

    tokenizer = MacedonianTokenizer()
    toks, ling = extract_mk_linguistic_features("Здраво Македонија.", tokenizer)
    tokens_t = torch.tensor([toks], dtype=torch.long)
    ling_t = torch.from_numpy(ling).unsqueeze(0).float()
    spk_e = model.spk_emb(torch.tensor([0], dtype=torch.long))
    ls = torch.tensor([1.0], dtype=torch.float32)
    ps = torch.tensor([0.0], dtype=torch.float32)
    isc = torch.tensor([1.0], dtype=torch.float32)
    esc = torch.tensor([1.0], dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (tokens_t, ling_t, spk_e, ls, ps, isc, esc),
        str(out_onnx),
        input_names=["tokens", "ling", "spk_emb", "length_scale", "pitch_semitones", "intonation_scale", "energy_scale"],
        output_names=["mel"],
        dynamic_axes={
            "tokens": {1: "text_len"},
            "ling": {1: "text_len"},
            "mel": {2: "mel_len"},
        },
        opset_version=17,
    )

    # Save speaker embeddings + Generic Male/Female centroids alongside the ONNX file
    spk_vecs: dict[str, list[float]] = {}
    with torch.no_grad():
        for name, idx in spk_map.items():
            spk_vecs[name] = model.spk_emb(torch.tensor([idx])).squeeze(0).tolist()
        for vkey in ("__GENERIC_M__", "__GENERIC_F__"):
            spk_vecs[vkey] = _build_maika_synthetic_spk(model, spk_map, vkey, "cpu").squeeze(0).tolist()
    meta_path = out_onnx.with_suffix(".json")
    meta_path.write_text(
        json.dumps(
            {
                "vocab": tokenizer.vocab,
                "sample_rate": 24000,
                "n_mels": model.n_mels,
                "vocoder": "charactr/vocos-mel-24khz",
                "speakers": spk_vecs,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "onnx_path": str(out_onnx),
        "onnx_filename": out_onnx.name,
        "size_mb": round(out_onnx.stat().st_size / (1024**2), 2),
        "meta_path": str(meta_path),
    }
