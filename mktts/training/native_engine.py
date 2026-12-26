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

try:
    from numba import njit, prange

    _HAS_NUMBA = True
except Exception:
    _HAS_NUMBA = False

    def njit(*args: Any, **kwargs: Any) -> Any:  # type: ignore[misc]
        def _wrap(fn: Any) -> Any:
            return fn

        return _wrap

    prange = range  # type: ignore[assignment]

# Native Macedonian Cyrillic alphabet (31 letters) + punctuation
MK_CHARS = (
    "абвгдѓежзѕијклљмнњопрстќуфхцчџш"
    " .,?!-:;\"'()"
    "0123456789"
)


class MacedonianTokenizer:
    """Character-level tokenizer for Macedonian Cyrillic (near-100% phonemic orthography)."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self) -> None:
        self.vocab: list[str] = ["<pad>", "<bos>", "<eos>", "<unk>", *list(MK_CHARS)]
        self.char_to_id: dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        from ..dataset.mk_numbers import normalize_mk_numbers

        norm = normalize_mk_numbers(text).lower().strip()
        ids = [self.BOS_ID]
        for ch in norm:
            ids.append(self.char_to_id.get(ch, self.UNK_ID))
        ids.append(self.EOS_ID)
        return ids


@njit(cache=True)
def _mas_single_jit(log_prob: np.ndarray, t_x: int, t_y: int) -> np.ndarray:
    """JIT-compiled Monotonic Alignment Search (~150x faster than Python loops)."""
    Q = np.full((t_x, t_y), -1e9, dtype=np.float32)
    Q[0, 0] = log_prob[0, 0]
    for y in range(1, t_y):
        Q[0, y] = Q[0, y - 1] + log_prob[0, y]
    for x in range(1, t_x):
        for y in range(x, t_y):
            prev = Q[x - 1, y - 1]
            if y > x and Q[x, y - 1] > prev:
                prev = Q[x, y - 1]
            Q[x, y] = prev + log_prob[x, y]

    path = np.zeros((t_x, t_y), dtype=np.float32)
    x = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[x, y] = 1.0
        if x > 0 and y > 0:
            if y == x or Q[x - 1, y - 1] >= Q[x, y - 1]:
                x -= 1
    return path


@njit(parallel=True, cache=True)
def _mas_batch_jit(
    mu_np: np.ndarray,
    mel_np: np.ndarray,
    t_lens: np.ndarray,
    m_lens: np.ndarray,
    n_mels: int,
) -> np.ndarray:
    """Parallel Numba JIT MAS across the entire batch (~8 ms per batch of 16)."""
    B = mu_np.shape[0]
    T_x_max = mu_np.shape[1]
    T_y_max = mel_np.shape[1]
    attn = np.zeros((B, T_x_max, T_y_max), dtype=np.float32)
    inv_m = -0.5 / float(n_mels)

    for b in prange(B):
        tx = int(t_lens[b])
        ty = int(m_lens[b])
        if tx <= 0 or ty <= 0:
            continue
        if tx > ty:
            tx = ty
        log_p = np.empty((tx, ty), dtype=np.float32)
        for x in range(tx):
            for y in range(ty):
                s = np.float32(0.0)
                for m in range(n_mels):
                    diff = mu_np[b, x, m] - mel_np[b, y, m]
                    s += diff * diff
                log_p[x, y] = s * inv_m
        path = _mas_single_jit(log_p, tx, ty)
        for x in range(tx):
            for y in range(ty):
                attn[b, x, y] = path[x, y]
    return attn


def monotonic_alignment_search(log_prob: np.ndarray) -> np.ndarray:
    t_x, t_y = log_prob.shape
    return _mas_single_jit(log_prob.astype(np.float32), t_x, t_y)


def length_regulate(x: torch.Tensor, durations: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """Expand [B, T_text, C] -> [B, T_mel, C] using integer durations [B, T_text]."""
    B, _, C = x.shape
    outputs: list[torch.Tensor] = []
    lengths: list[int] = []
    for b in range(B):
        d = durations[b].long().clamp(min=0)
        rep = torch.repeat_interleave(x[b], d, dim=0)
        if rep.shape[0] == 0:
            rep = x[b, :1]
        outputs.append(rep)
        lengths.append(rep.shape[0])
    target_len = max_len or max(lengths)
    out = x.new_zeros((B, target_len, C))
    for b, rep in enumerate(outputs):
        L = min(rep.shape[0], target_len)
        out[b, :L] = rep[:L]
    return out


class ChannelLayerNorm(nn.Module):
    """Per-frame LayerNorm over channel dim for [B, C, T] tensors (zero padding leakage!)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class SinusoidalPosEmb(nn.Module):
    """Standard sinusoidal positional encoding for Transformer text encoder."""

    def __init__(self, dim: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)].to(dtype=x.dtype)


class SinusoidalTimeEmb(nn.Module):
    """Scaled sinusoidal time embedding (t * 1000.0) so t in [0, 1] spans full frequency spectrum."""

    def __init__(self, dim: int, scale: float = 1000.0) -> None:
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = (t * self.scale)[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, time_dim: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm1 = ChannelLayerNorm(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.time_proj = nn.Linear(time_dim, channels)
        self.norm2 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x))) * mask
        h = h + self.time_proj(F.silu(t_emb))[:, :, None]
        h = self.conv2(F.silu(self.norm2(h))) * mask
        return (x + h) * mask


class DurationPredictor(nn.Module):
    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm1 = ChannelLayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.norm2 = ChannelLayerNorm(channels)
        self.drop = nn.Dropout(0.1)
        self.proj = nn.Conv1d(channels, 1, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], mask: [B, T] -> returns log_dur [B, T]
        m3 = mask.unsqueeze(1)
        h = x.transpose(1, 2) * m3
        h = self.drop(F.gelu(self.norm1(self.conv1(h)))) * m3
        h = self.drop(F.gelu(self.norm2(self.conv2(h)))) * m3
        return self.proj(h).squeeze(1) * mask


MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "small": {"d_model": 256, "n_enc_layers": 4, "n_flow_blocks": 6, "use_flow_attn": False},
    "medium": {"d_model": 384, "n_enc_layers": 6, "n_flow_blocks": 10, "use_flow_attn": True},
    "large": {"d_model": 512, "n_enc_layers": 6, "n_flow_blocks": 12, "use_flow_attn": True},
}


class FlowAttnBlock(nn.Module):
    """Lightweight pre-norm self-attention over mel frames for sharper long-range prosody."""

    def __init__(self, channels: int, nhead: int = 6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, nhead, dropout=0.05, batch_first=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], mask: [B, 1, T]
        xt = x.transpose(1, 2)  # [B, T, C]
        key_pad = mask.squeeze(1) == 0
        h = self.norm(xt)
        out, _ = self.attn(h, h, h, key_padding_mask=key_pad, need_weights=False)
        return (x + out.transpose(1, 2)) * mask


class MKFlowTTS(nn.Module):
    """
    Production Pure-PyTorch Multi-Speaker Flow-Matching TTS (Matcha-TTS / OT-CFM paradigm)
    with per-bin Vocos mel normalization, sinusoidal PosEnc, padding-safe ChannelLayerNorm,
    scaled time embeddings, CFG conditioning dropout, optional Flow Self-Attention (v2),
    and 2nd-order Midpoint ODE synthesis.
    """

    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 100,
        d_model: int = 256,
        num_speakers: int = 1,
        n_enc_layers: int = 4,
        n_flow_blocks: int = 6,
        use_flow_attn: bool = False,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model
        self.num_speakers = max(1, num_speakers)
        self.n_enc_layers = n_enc_layers
        self.n_flow_blocks = n_flow_blocks
        self.use_flow_attn = use_flow_attn

        # Registered mel normalization buffers (computed from training set before epoch 1)
        self.register_buffer("mel_mean", torch.full((1, n_mels, 1), -5.5))
        self.register_buffer("mel_std", torch.full((1, n_mels, 1), 2.5))

        nhead = 8 if d_model >= 512 else (6 if d_model == 384 else 4)
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = SinusoidalPosEmb(d_model)
        self.spk_emb = nn.Embedding(self.num_speakers, d_model)
        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=8)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers)
        self.prior_proj = nn.Linear(d_model, n_mels)
        self.dur_pred = DurationPredictor(d_model)

        # OT-CFM Velocity Estimator (padding-safe 1D Dilated ResNet + optional Flow Self-Attention)
        self.time_emb = SinusoidalTimeEmb(d_model, scale=1000.0)
        self.in_proj = nn.Conv1d(n_mels * 2, d_model, 1)
        dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList(
            [
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=dilations[i % (4 if n_flow_blocks >= 8 else 3)])
                for i in range(n_flow_blocks)
            ]
        )
        self.flow_attns = nn.ModuleDict()
        if use_flow_attn:
            for idx in (n_flow_blocks // 3, (2 * n_flow_blocks) // 3):
                self.flow_attns[str(idx)] = FlowAttnBlock(d_model, nhead=nhead)
        self.out_proj = nn.Sequential(
            ChannelLayerNorm(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, n_mels, 1),
        )

    def set_mel_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mel_mean.copy_(mean.view(1, self.n_mels, 1).to(self.mel_mean.device))
        self.mel_std.copy_(std.view(1, self.n_mels, 1).clamp(min=0.25).to(self.mel_std.device))

    def normalize_mel(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean.to(mel.dtype)) / self.mel_std.to(mel.dtype)

    def denormalize_mel(self, mel_norm: torch.Tensor) -> torch.Tensor:
        return mel_norm * self.mel_std.to(mel_norm.dtype) + self.mel_mean.to(mel_norm.dtype)

    def encode_text(
        self,
        tokens: torch.Tensor,
        text_lengths: torch.Tensor,
        speaker_ids: torch.Tensor | None = None,
        spk_emb_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = tokens.shape
        if spk_emb_override is not None:
            spk_e = spk_emb_override.to(device=tokens.device, dtype=self.spk_emb.weight.dtype)
        else:
            if speaker_ids is None:
                speaker_ids = torch.zeros(B, device=tokens.device, dtype=torch.long)
            spk_e = self.spk_emb(speaker_ids.clamp(0, self.num_speakers - 1))  # [B, d_model]
        text_mask = (torch.arange(T, device=tokens.device)[None, :] < text_lengths[:, None]).float()
        x = self.emb(tokens) * math.sqrt(self.d_model)
        x = self.pos_emb(x)
        x = (x + self.pos_conv(x.transpose(1, 2)).transpose(1, 2)) * text_mask.unsqueeze(-1)
        h = self.encoder(x, src_key_padding_mask=(text_mask == 0))
        h = (h + spk_e[:, None, :]) * text_mask.unsqueeze(-1)
        mu_text = self.prior_proj(h) * text_mask.unsqueeze(-1)
        return h, mu_text, text_mask, spk_e

    def predict_velocity(
        self,
        xt: torch.Tensor,
        t: torch.Tensor,
        cond_mu: torch.Tensor,
        mel_mask: torch.Tensor,
        spk_e: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_e = self.time_emb(t)
        if spk_e is not None:
            t_e = t_e + spk_e
        h = self.in_proj(torch.cat([xt, cond_mu], dim=1)) * mel_mask
        for idx, blk in enumerate(self.blocks):
            h = blk(h, t_e, mel_mask)
            if str(idx) in self.flow_attns:
                h = self.flow_attns[str(idx)](h, mel_mask)
        return self.out_proj(h) * mel_mask

    def forward_loss(
        self,
        tokens: torch.Tensor,
        text_lengths: torch.Tensor,
        mel_raw: torch.Tensor,
        mel_lengths: torch.Tensor,
        speaker_ids: torch.Tensor | None = None,
        cfg_drop_prob: float = 0.1,
    ) -> dict[str, torch.Tensor]:
        """
        tokens: [B, T_text], mel_raw: [B, n_mels, T_mel] (raw Vocos log-mel), speaker_ids: [B]
        Internally normalizes mels to ~N(0,1) for clean OT-CFM training.
        """
        B, _, T_mel = mel_raw.shape
        mel_mask = (torch.arange(T_mel, device=mel_raw.device)[None, :] < mel_lengths[:, None]).float()
        mel_mask_3d = mel_mask.unsqueeze(1)  # [B, 1, T_mel]
        mel = self.normalize_mel(mel_raw) * mel_mask_3d

        h, mu_text, text_mask, spk_e = self.encode_text(tokens, text_lengths, speaker_ids=speaker_ids)

        # Compute MAS alignments in parallel via Numba JIT (~8 ms per batch)
        with torch.no_grad():
            mu_np = np.ascontiguousarray(mu_text.detach().float().cpu().numpy())
            mel_np = np.ascontiguousarray(mel.detach().float().transpose(1, 2).cpu().numpy())
            tl_np = text_lengths.detach().cpu().numpy().astype(np.int64)
            ml_np = mel_lengths.detach().cpu().numpy().astype(np.int64)
            attn = _mas_batch_jit(mu_np, mel_np, tl_np, ml_np, self.n_mels)
            attn_t = torch.from_numpy(attn).to(mel.device, non_blocking=True)
            gt_dur = attn_t.sum(dim=-1)  # [B, T_text]

        # Align prior mu_text -> [B, n_mels, T_mel]
        mu_aligned = torch.bmm(mu_text.transpose(1, 2), attn_t) * mel_mask_3d

        # 1. Prior mel reconstruction loss (in normalized mel space)
        denom_mel = mel_mask_3d.sum() * self.n_mels + 1e-6
        loss_mel = F.l1_loss(mu_aligned, mel, reduction="sum") / denom_mel

        # 2. Duration predictor loss
        log_dur_pred = self.dur_pred(h.detach(), text_mask)
        log_dur_gt = torch.log(gt_dur + 1.0) * text_mask
        loss_dur = F.mse_loss(log_dur_pred, log_dur_gt, reduction="sum") / (text_mask.sum() + 1e-6)

        # 3. OT-CFM Flow-matching loss with 10% CFG conditioning dropout during training
        t = torch.rand(B, device=mel.device, dtype=mel.dtype)
        x0 = torch.randn_like(mel)
        t_view = t[:, None, None]
        xt = (1.0 - t_view) * x0 + t_view * mel
        v_target = mel - x0
        cond_mu = mu_aligned.detach()
        cond_spk = spk_e
        if self.training and cfg_drop_prob > 0.0:
            keep = (torch.rand(B, device=mel.device) >= cfg_drop_prob).to(mel.dtype)
            cond_mu = cond_mu * keep[:, None, None]
            cond_spk = cond_spk * keep[:, None]
        v_pred = self.predict_velocity(xt, t, cond_mu, mel_mask_3d, spk_e=cond_spk)
        loss_flow = F.mse_loss(v_pred, v_target * mel_mask_3d, reduction="sum") / denom_mel

        loss_total = loss_flow + 0.5 * loss_mel + 0.5 * loss_dur

        # Real spectral distortion in dB on denormalized Vocos log-mels
        with torch.no_grad():
            mu_raw = self.denormalize_mel(mu_aligned) * mel_mask_3d
            mcd_db = (10.0 / math.log(10.0)) * math.sqrt(2.0) * F.l1_loss(
                mu_raw, mel_raw * mel_mask_3d, reduction="sum"
            ) / denom_mel

        return {
            "loss_total": loss_total,
            "loss_mel": loss_mel,
            "loss_dur": loss_dur,
            "loss_flow": loss_flow,
            "mcd_db": mcd_db,
        }

    @torch.no_grad()
    def infer_mel(
        self,
        tokens: torch.Tensor,
        speaker_id: int = 0,
        n_steps: int = 16,
        temperature: float = 0.667,
        length_scale: float = 1.0,
        cfg_scale: float = 1.5,
        spk_emb_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Synthesize denormalized Vocos mel [1, n_mels, T_mel] via 2nd-order Midpoint ODE + CFG."""
        text_lengths = torch.tensor([tokens.shape[1]], device=tokens.device, dtype=torch.long)
        spk_t = torch.tensor([speaker_id], device=tokens.device, dtype=torch.long)
        h, mu_text, text_mask, spk_e = self.encode_text(
            tokens, text_lengths, speaker_ids=spk_t, spk_emb_override=spk_emb_override
        )
        log_dur = self.dur_pred(h, text_mask)
        dur = torch.clamp(torch.round((torch.exp(log_dur) - 1.0) * length_scale), min=1.0)
        mu_aligned = length_regulate(mu_text, dur).transpose(1, 2)  # [1, M, T_mel]
        mel_mask = torch.ones((1, 1, mu_aligned.shape[-1]), device=tokens.device, dtype=mu_aligned.dtype)
        zeros_mu = torch.zeros_like(mu_aligned)
        zeros_spk = torch.zeros_like(spk_e)

        def guided_vel(x_in: torch.Tensor, t_val: torch.Tensor) -> torch.Tensor:
            v_cond = self.predict_velocity(x_in, t_val, mu_aligned, mel_mask, spk_e=spk_e)
            if cfg_scale <= 1.0:
                return v_cond
            v_uncond = self.predict_velocity(x_in, t_val, zeros_mu, mel_mask, spk_e=zeros_spk)
            return v_uncond + cfg_scale * (v_cond - v_uncond)

        x = torch.randn_like(mu_aligned) * temperature
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((1,), i * dt, device=tokens.device, dtype=mu_aligned.dtype)
            t_mid = torch.full((1,), (i + 0.5) * dt, device=tokens.device, dtype=mu_aligned.dtype)
            v1 = guided_vel(x, t0)
            x_mid = x + 0.5 * dt * v1
            v2 = guided_vel(x_mid, t_mid)
            x = x + dt * v2
        return self.denormalize_mel(x)


_VOCOS_CACHE: dict[str, Any] = {}


def load_vocos(device: str = "cuda") -> Any:
    """Lazy-load pretrained language-agnostic Vocos 24 kHz neural vocoder (anonymous download, immune to expired HF tokens)."""
    key = device
    if key not in _VOCOS_CACHE:
        from huggingface_hub import hf_hub_download
        from vocos import Vocos

        # Explicitly pass token=False for this public repo so expired ~/.cache/huggingface/token never triggers 401
        cfg_path = hf_hub_download("charactr/vocos-mel-24khz", "config.yaml", token=False)
        model_path = hf_hub_download("charactr/vocos-mel-24khz", "pytorch_model.bin", token=False)
        vocos = Vocos.from_hparams(cfg_path)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        vocos.load_state_dict(state)
        vocos = vocos.to(device).eval()
        _VOCOS_CACHE[key] = vocos
    return _VOCOS_CACHE[key]


def extract_vocos_mel(wav_path: Path, vocos: Any, device: str = "cuda") -> torch.Tensor:
    """Load WAV, resample to 24 kHz if needed, and extract exact Vocos 100-bin mel [100, T]."""
    import torchaudio

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    wav = torch.from_numpy(audio).unsqueeze(0)
    if sr != 24000:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=24000)
    wav = wav.to(device)
    with torch.no_grad():
        mel = vocos.feature_extractor(wav)  # [1, 100, T]
    return mel.squeeze(0).cpu()  # [100, T]


def _build_synthetic_speaker_emb(
    model: MKFlowTTS, spk_map: dict[str, int], virtual_key: str, device: str
) -> torch.Tensor:
    """Build norm-matched Generic Male/Female centroid or Random NPC blend in spk_emb space."""
    suffix = "_M" if virtual_key.endswith("_M__") else "_F"
    ids = [idx for name, idx in spk_map.items() if name.endswith(suffix)]
    if not ids:
        ids = list(spk_map.values()) or [0]
    idx_t = torch.tensor(ids, device=device, dtype=torch.long).clamp(0, model.num_speakers - 1)
    embs = model.spk_emb(idx_t)  # [K, d_model]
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


def synthesize_with_native_checkpoint(
    ckpt_path: Path,
    text: str,
    out_wav: Path,
    speaker: str | None = None,
    device: str | None = None,
    n_steps: int = 24,
    temperature: float = 0.50,
    cfg_scale: float = 1.5,
    length_scale: float = 1.0,
) -> tuple[float, float]:
    """Run real neural Macedonian TTS inference (MKFlowTTS + Vocos 24 kHz) and return (duration_sec, rtf)."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = MacedonianTokenizer()
    payload = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
    spk_map: dict[str, int] = payload.get("speaker_to_id") or {"spk_0": 0}
    num_speakers = int(payload.get("num_speakers", max(1, len(spk_map))))
    model = MKFlowTTS(
        vocab_size=payload.get("vocab_size", tokenizer.vocab_size),
        n_mels=payload.get("n_mels", 100),
        d_model=payload.get("d_model", 256),
        num_speakers=num_speakers,
        n_enc_layers=payload.get("n_enc_layers", 4),
        n_flow_blocks=payload.get("n_flow_blocks", 6),
        use_flow_attn=bool(payload.get("use_flow_attn", False)),
    ).to(dev)
    model.load_state_dict(payload["model_state"], strict=False)
    model.eval()
    vocos = load_vocos(dev)

    spk_override = None
    if speaker in ("__GENERIC_M__", "__GENERIC_F__", "__RANDOM_M__", "__RANDOM_F__"):
        spk_override = _build_synthetic_speaker_emb(model, spk_map, speaker, dev)
        spk_id = 0
    else:
        spk_id = spk_map.get(speaker, 0) if speaker else 0

    tokens = torch.tensor([tokenizer.encode(text)], device=dev, dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        mel = model.infer_mel(
            tokens,
            speaker_id=spk_id,
            n_steps=max(4, min(64, int(n_steps))),
            temperature=float(temperature),
            length_scale=float(length_scale),
            cfg_scale=float(cfg_scale),
            spk_emb_override=spk_override,
        )
        wav = vocos.decode(mel).squeeze(0).float().cpu().numpy()
    if dev == "cuda":
        torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t0

    peak = float(np.max(np.abs(wav)) + 1e-6)
    wav = np.clip(wav / peak * 0.88, -1.0, 1.0)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, 24000, subtype="PCM_16")
    dur = round(len(wav) / 24000.0, 3)
    rtf = round(infer_sec / max(dur, 1e-3), 4)
    return dur, rtf
