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

from ..training.native_engine import (
    ChannelLayerNorm,
    DurationPredictor,
    MacedonianTokenizer,
    _mas_batch_jit,
    length_regulate,
)
from .mk_linguistics import extract_mk_linguistic_features

WORLD_SR = 24000
WORLD_FRAME_MS = 10.0  # 100 fps (fast, crisp, compact)
N_MGC = 48
N_BAP = 3
PARAM_DIM = N_MGC + N_BAP + 2  # 48 MGC + 3 BAP + 1 log_f0 + 1 vuv = 53


def extract_world_features(wav_path: Path, target_f0_hz: float | None = None) -> np.ndarray | None:
    """
    Extract RHVoice/WORLD parametric acoustic features [53, T] at 24 kHz / 10ms hop:
      - MGC (48 dims): coded spectral envelope
      - BAP (3 dims): coded band aperiodicity
      - log_f0 (1 dim): linearly interpolated log fundamental frequency
      - vuv (1 dim): voiced/unvoiced flag (0 or 1)
    If target_f0_hz is set, normalizes the clip's voiced pitch mean toward target_f0_hz
    so pooling 10+ male (or female) speakers yields one clean Generic Male / Female voice!
    """
    import pyworld as pw
    from scipy import signal as sp_signal

    if not wav_path.exists():
        return None
    audio, sr = sf.read(str(wav_path), dtype="float64")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size < int(sr * 0.4):
        return None
    if sr != WORLD_SR:
        g = math.gcd(sr, WORLD_SR)
        audio = sp_signal.resample_poly(audio, WORLD_SR // g, sr // g).astype(np.float64)

    # Fast DIO + StoneMask pitch extraction + CheapTrick spectrum + D4C aperiodicity
    f0, t = pw.dio(audio, WORLD_SR, frame_period=WORLD_FRAME_MS, f0_floor=65.0, f0_ceil=380.0)
    f0 = pw.stonemask(audio, f0, t, WORLD_SR)
    sp = pw.cheaptrick(audio, f0, t, WORLD_SR)
    ap = pw.d4c(audio, f0, t, WORLD_SR)

    mgc = pw.code_spectral_envelope(sp, WORLD_SR, N_MGC)  # [T, 48]
    bap = pw.code_aperiodicity(ap, WORLD_SR)  # [T, 3]
    if bap.shape[1] < N_BAP:
        bap = np.pad(bap, ((0, 0), (0, N_BAP - bap.shape[1])))
    else:
        bap = bap[:, :N_BAP]

    vuv = (f0 > 1.0).astype(np.float32)
    voiced_idx = np.where(vuv > 0.5)[0]
    if voiced_idx.size < 4:
        return None

    log_f0 = np.zeros_like(f0, dtype=np.float32)
    lf0_voiced = np.log(np.clip(f0[voiced_idx], 60.0, 420.0)).astype(np.float32)
    # Speaker-adaptive pitch centering for clean Generic Male / Female pooling
    if target_f0_hz is not None and target_f0_hz > 50.0:
        clip_med = float(np.median(lf0_voiced))
        lf0_voiced = lf0_voiced - clip_med + math.log(target_f0_hz)
    log_f0 = np.interp(np.arange(len(f0)), voiced_idx, lf0_voiced).astype(np.float32)

    feats = np.concatenate([mgc.astype(np.float32), bap.astype(np.float32), log_f0[:, None], vuv[:, None]], axis=1)
    return feats.T.copy()  # [53, T]


class MKParametricSPSS(nn.Module):
    """
    Ultra-compact (~1.2M params, ~2.5 MB in fp16) RHVoice/FEEIT-style Statistical Parametric
    acoustic model predicting WORLD parameters (MGC + BAP + Log-F0 + VUV) + Duration.
    Runs 100% on CPU (0 MB GPU VRAM) at RTF < 0.08!
    """

    def __init__(self, vocab_size: int, d_model: int = 160, param_dim: int = PARAM_DIM) -> None:
        super().__init__()
        self.d_model = d_model
        self.param_dim = param_dim
        self.register_buffer("feat_mean", torch.zeros(1, param_dim, 1))
        self.register_buffer("feat_std", torch.ones(1, param_dim, 1))

        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.ling_proj = nn.Linear(6, d_model)
        self.enc_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2),
            ChannelLayerNorm(d_model),
            nn.GELU(),
        )
        self.encoder = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.prior_proj = nn.Linear(d_model, param_dim)
        self.dur_pred = DurationPredictor(d_model)

        # Lightweight parametric frame decoder (predicts smooth MGC/BAP/F0/VUV trajectories)
        self.dec_in = nn.Conv1d(d_model + param_dim, d_model, 1)
        self.dec_conv1 = nn.Sequential(nn.Conv1d(d_model, d_model, 5, padding=2), ChannelLayerNorm(d_model), nn.GELU())
        self.dec_conv2 = nn.Sequential(nn.Conv1d(d_model, d_model, 5, padding=4, dilation=2), ChannelLayerNorm(d_model), nn.GELU())
        self.dec_gru = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.out_proj = nn.Linear(d_model, param_dim)

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean.view(1, self.param_dim, 1).to(self.feat_mean.device))
        self.feat_std.copy_(std.view(1, self.param_dim, 1).clamp(min=0.05).to(self.feat_std.device))

    def encode_text(self, tokens: torch.Tensor, ling: torch.Tensor, text_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = tokens.shape
        text_mask = (torch.arange(T, device=tokens.device)[None, :] < text_lengths[:, None]).float()
        x = (self.emb(tokens) + self.ling_proj(ling)) * text_mask.unsqueeze(-1)
        x = x + self.enc_conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.encoder(x)
        h = h * text_mask.unsqueeze(-1)
        prior = self.prior_proj(h) * text_mask.unsqueeze(-1)
        return h, prior, text_mask

    def decode_frames(self, h_exp: torch.Tensor, prior_exp: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        # h_exp: [B, T_f, d_model], prior_exp: [B, T_f, param_dim], frame_mask: [B, 1, T_f]
        x = torch.cat([h_exp.transpose(1, 2), prior_exp.transpose(1, 2)], dim=1) * frame_mask
        h = self.dec_in(x) * frame_mask
        h = (h + self.dec_conv1(h)) * frame_mask
        h = (h + self.dec_conv2(h)) * frame_mask
        y, _ = self.dec_gru(h.transpose(1, 2))
        out = (self.out_proj(y) + prior_exp) * frame_mask.transpose(1, 2)
        return out.transpose(1, 2)  # [B, param_dim, T_f]

    def forward_loss(
        self,
        tokens: torch.Tensor,
        ling: torch.Tensor,
        text_lengths: torch.Tensor,
        feats_raw: torch.Tensor,
        feat_lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, _, T_f = feats_raw.shape
        f_mask = (torch.arange(T_f, device=feats_raw.device)[None, :] < feat_lengths[:, None]).float()
        f_mask_3d = f_mask.unsqueeze(1)

        # Normalize continuous features (MGC, BAP, log_f0); keep VUV (last channel) in [0, 1]
        feats_norm = (feats_raw - self.feat_mean.to(feats_raw.dtype)) / self.feat_std.to(feats_raw.dtype)
        feats_norm = feats_norm * f_mask_3d
        vuv_gt = feats_raw[:, -1:, :] * f_mask_3d

        h, prior, text_mask = self.encode_text(tokens, ling, text_lengths)

        # Align on the 24 core spectral/formant MGC bins (0..23) via Numba parallel MAS
        # (ignoring noisy high-frequency MGC bins & BAP gives sharper character boundaries)
        align_dims = 24
        with torch.no_grad():
            mu_np = np.ascontiguousarray(prior[:, :, :align_dims].detach().float().cpu().numpy())
            y_np = np.ascontiguousarray(feats_norm[:, :align_dims, :].detach().float().transpose(1, 2).cpu().numpy())
            tl_np = text_lengths.detach().cpu().numpy().astype(np.int64)
            fl_np = feat_lengths.detach().cpu().numpy().astype(np.int64)
            attn = _mas_batch_jit(mu_np, y_np, tl_np, fl_np, align_dims)
            attn_t = torch.from_numpy(attn).to(feats_raw.device, non_blocking=True)
            gt_dur = attn_t.sum(dim=-1)

        prior_exp = torch.bmm(attn_t.transpose(1, 2), prior)  # [B, T_f, param_dim]
        h_exp = torch.bmm(attn_t.transpose(1, 2), h)  # [B, T_f, d_model]
        pred = self.decode_frames(h_exp, prior_exp, f_mask_3d)  # [B, param_dim, T_f]

        denom_mgc = f_mask_3d.sum() * N_MGC + 1e-6
        denom_bap = f_mask_3d.sum() * N_BAP + 1e-6
        denom_f0 = (f_mask_3d * vuv_gt).sum() + 1e-6

        loss_prior = F.l1_loss(prior_exp.transpose(1, 2)[:, :-1, :] * f_mask_3d, feats_norm[:, :-1, :], reduction="sum") / (
            f_mask_3d.sum() * (self.param_dim - 1) + 1e-6
        )
        loss_mgc = F.l1_loss(pred[:, :N_MGC, :] * f_mask_3d, feats_norm[:, :N_MGC, :], reduction="sum") / denom_mgc
        loss_bap = F.l1_loss(pred[:, N_MGC : N_MGC + N_BAP, :] * f_mask_3d, feats_norm[:, N_MGC : N_MGC + N_BAP, :], reduction="sum") / denom_bap
        loss_f0 = F.l1_loss(pred[:, -2:-1, :] * f_mask_3d * vuv_gt, feats_norm[:, -2:-1, :] * vuv_gt, reduction="sum") / denom_f0
        loss_vuv = F.binary_cross_entropy_with_logits(pred[:, -1:, :], vuv_gt, reduction="none")
        loss_vuv = (loss_vuv * f_mask_3d).sum() / (f_mask_3d.sum() + 1e-6)

        log_dur_pred = self.dur_pred(h.detach(), text_mask)
        log_dur_gt = torch.log(gt_dur + 1.0) * text_mask
        loss_dur = F.mse_loss(log_dur_pred, log_dur_gt, reduction="sum") / (text_mask.sum() + 1e-6)

        loss_total = loss_mgc + 0.5 * loss_f0 + 0.3 * loss_bap + 0.3 * loss_vuv + 0.4 * loss_prior + 0.4 * loss_dur
        return {
            "loss_total": loss_total,
            "loss_mgc": loss_mgc,
            "loss_f0": loss_f0,
            "loss_dur": loss_dur,
        }

    @torch.no_grad()
    def infer_world_params(
        self,
        tokens: torch.Tensor,
        ling: torch.Tensor,
        speed: float = 1.0,
    ) -> np.ndarray:
        text_lengths = torch.tensor([tokens.shape[1]], device=tokens.device, dtype=torch.long)
        h, prior, text_mask = self.encode_text(tokens, ling, text_lengths)
        log_dur = self.dur_pred(h, text_mask)
        dur = torch.clamp(torch.round((torch.exp(log_dur) - 1.0) / max(0.5, speed)), min=1.0)
        h_exp = length_regulate(h, dur)
        prior_exp = length_regulate(prior, dur)
        f_mask = torch.ones((1, 1, h_exp.shape[1]), device=tokens.device, dtype=h_exp.dtype)
        pred_norm = self.decode_frames(h_exp, prior_exp, f_mask)  # [1, 53, T_f]

        cont = pred_norm[:, :-1, :] * self.feat_std[:, :-1, :].to(pred_norm.dtype) + self.feat_mean[:, :-1, :].to(pred_norm.dtype)
        vuv_prob = torch.sigmoid(pred_norm[:, -1:, :])
        out = torch.cat([cont, vuv_prob], dim=1).squeeze(0).float().cpu().numpy()  # [53, T_f]
        return out


def synthesize_world_spss(
    voice_path: Path,
    text: str,
    out_wav: Path,
    pitch_shift: float = 1.0,
    speed: float = 1.0,
    breathiness: float = 1.0,
) -> dict[str, Any]:
    """
    100% CPU (0 MB GPU VRAM) RHVoice-style parametric synthesis via WORLD vocoder.
    Returns duration_sec, rtf, and model_size_mb.
    """
    import pyworld as pw

    t0 = time.perf_counter()
    tokenizer = MacedonianTokenizer()
    payload = torch.load(str(voice_path), map_location="cpu", weights_only=False)
    model = MKParametricSPSS(
        vocab_size=payload.get("vocab_size", tokenizer.vocab_size),
        d_model=payload.get("d_model", 160),
    )
    # Restore fp16 compact weights cleanly to fp32 on CPU
    state = {k: v.float() for k, v in payload["model_state"].items()}
    model.load_state_dict(state, strict=False)
    model.eval()

    tok_ids, ling_np = extract_mk_linguistic_features(text, tokenizer)
    tokens = torch.tensor([tok_ids], dtype=torch.long)
    ling = torch.from_numpy(ling_np).unsqueeze(0)

    params = model.infer_world_params(tokens, ling, speed=speed)  # [53, T_f]
    mgc = np.ascontiguousarray(params[:N_MGC, :].T, dtype=np.float64)
    bap = np.ascontiguousarray(params[N_MGC : N_MGC + N_BAP, :].T, dtype=np.float64)
    log_f0 = params[-2, :].astype(np.float64)
    vuv = params[-1, :] > 0.45

    f0 = np.where(vuv, np.exp(np.clip(log_f0, math.log(65.0), math.log(400.0))) * float(pitch_shift), 0.0)
    f0 = np.ascontiguousarray(f0, dtype=np.float64)

    fft_size = pw.get_cheaptrick_fft_size(WORLD_SR)
    sp = pw.decode_spectral_envelope(mgc, WORLD_SR, fft_size)
    ap = pw.decode_aperiodicity(bap, WORLD_SR, fft_size)
    ap = np.clip(ap * float(breathiness), 0.0, 1.0)

    wav = pw.synthesize(f0, sp, ap, WORLD_SR, frame_period=WORLD_FRAME_MS)
    peak = float(np.max(np.abs(wav)) + 1e-6)
    wav = np.clip(wav / peak * 0.86, -1.0, 1.0).astype(np.float32)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, WORLD_SR, subtype="PCM_16")
    infer_sec = time.perf_counter() - t0
    dur = round(len(wav) / float(WORLD_SR), 3)
    rtf = round(infer_sec / max(dur, 1e-3), 4)
    size_mb = round(voice_path.stat().st_size / (1024**2), 2)
    return {"duration_sec": dur, "rtf": rtf, "model_size_mb": size_mb}
