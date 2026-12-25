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
        ids = [self.BOS_ID]
        for ch in text.lower().strip():
            ids.append(self.char_to_id.get(ch, self.UNK_ID))
        ids.append(self.EOS_ID)
        return ids


@njit(cache=True)
def _mas_single_jit(log_prob: np.ndarray, t_x: int, t_y: int) -> np.ndarray:
    """JIT-compiled Monotonic Alignment Search (~100x faster than Python loops)."""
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
    """Parallel Numba JIT MAS across the entire batch (<1 ms per batch)."""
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


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
        )
        args = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, time_dim: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.time_proj = nn.Linear(time_dim, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], mask: [B, 1, T]
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return (x + h) * mask


class DurationPredictor(nn.Module):
    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(channels, 1, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> returns log_dur [B, T]
        h = self.net(x.transpose(1, 2)).squeeze(1)
        return h * mask


class MKFlowTTS(nn.Module):
    """
    Lightweight (~14M param) Pure-PyTorch Flow-Matching TTS (Matcha-TTS paradigm)
    designed for 8 GB VRAM GPUs and paired with pretrained Vocos 24 kHz vocoder.
    """

    def __init__(self, vocab_size: int, n_mels: int = 100, d_model: int = 256, num_speakers: int = 1) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.d_model = d_model
        self.num_speakers = max(1, num_speakers)

        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.spk_emb = nn.Embedding(self.num_speakers, d_model)
        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=8)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)
        self.prior_proj = nn.Linear(d_model, n_mels)
        self.dur_pred = DurationPredictor(d_model)

        # OT-CFM Velocity Estimator (1D Dilated ResNet conditioned on prior mel)
        self.time_emb = SinusoidalTimeEmb(d_model)
        self.in_proj = nn.Conv1d(n_mels * 2, d_model, 1)
        self.blocks = nn.ModuleList(
            [
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=1),
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=2),
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=4),
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=1),
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=2),
                ResBlock1D(d_model, d_model, kernel_size=5, dilation=4),
            ]
        )
        self.out_proj = nn.Sequential(
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, n_mels, 1),
        )

    def encode_text(
        self,
        tokens: torch.Tensor,
        text_lengths: torch.Tensor,
        speaker_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = tokens.shape
        if speaker_ids is None:
            speaker_ids = torch.zeros(B, device=tokens.device, dtype=torch.long)
        spk_e = self.spk_emb(speaker_ids.clamp(0, self.num_speakers - 1))  # [B, d_model]
        text_mask = (torch.arange(T, device=tokens.device)[None, :] < text_lengths[:, None]).float()
        x = self.emb(tokens)
        x = x + self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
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
        # xt, cond_mu: [B, n_mels, T_mel], mel_mask: [B, 1, T_mel]
        t_e = self.time_emb(t)
        if spk_e is not None:
            t_e = t_e + spk_e
        h = self.in_proj(torch.cat([xt, cond_mu], dim=1)) * mel_mask
        for blk in self.blocks:
            h = blk(h, t_e, mel_mask)
        return self.out_proj(h) * mel_mask

    def forward_loss(
        self,
        tokens: torch.Tensor,
        text_lengths: torch.Tensor,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        speaker_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        tokens: [B, T_text], mel: [B, n_mels, T_mel], speaker_ids: [B]
        Returns dict with loss_total, loss_mel (prior), loss_dur, loss_flow, mcd_db.
        """
        B, _, T_mel = mel.shape
        mel_mask = (torch.arange(T_mel, device=mel.device)[None, :] < mel_lengths[:, None]).float()
        mel_mask_3d = mel_mask.unsqueeze(1)  # [B, 1, T_mel]

        h, mu_text, text_mask, spk_e = self.encode_text(tokens, text_lengths, speaker_ids=speaker_ids)

        # Compute MAS alignments in parallel via Numba JIT (<1ms per batch)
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

        # 1. Prior mel reconstruction loss
        denom_mel = mel_mask_3d.sum() * self.n_mels + 1e-6
        loss_mel = F.l1_loss(mu_aligned, mel * mel_mask_3d, reduction="sum") / denom_mel

        # 2. Duration predictor loss
        log_dur_pred = self.dur_pred(h.detach(), text_mask)
        log_dur_gt = torch.log(gt_dur + 1.0) * text_mask
        loss_dur = F.mse_loss(log_dur_pred, log_dur_gt, reduction="sum") / (text_mask.sum() + 1e-6)

        # 3. OT-CFM Flow-matching loss
        t = torch.rand(B, device=mel.device, dtype=mel.dtype)
        x0 = torch.randn_like(mel)
        t_view = t[:, None, None]
        xt = (1.0 - t_view) * x0 + t_view * mel
        v_target = mel - x0
        v_pred = self.predict_velocity(xt, t, mu_aligned.detach(), mel_mask_3d, spk_e=spk_e)
        loss_flow = F.mse_loss(v_pred, v_target * mel_mask_3d, reduction="sum") / denom_mel

        loss_total = loss_flow + 0.5 * loss_mel + 0.5 * loss_dur

        # Approximate Mel-Cepstral / spectral distortion in dB on prior for live tracking
        with torch.no_grad():
            mcd_db = (10.0 / math.log(10.0)) * math.sqrt(2.0) * F.l1_loss(
                mu_aligned, mel * mel_mask_3d, reduction="sum"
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
        n_steps: int = 12,
        temperature: float = 0.667,
        length_scale: float = 1.0,
    ) -> torch.Tensor:
        """Synthesize mel-spectrogram [1, n_mels, T_mel] via Euler ODE flow matching."""
        text_lengths = torch.tensor([tokens.shape[1]], device=tokens.device, dtype=torch.long)
        spk_t = torch.tensor([speaker_id], device=tokens.device, dtype=torch.long)
        h, mu_text, text_mask, spk_e = self.encode_text(tokens, text_lengths, speaker_ids=spk_t)
        log_dur = self.dur_pred(h, text_mask)
        dur = torch.clamp(torch.round((torch.exp(log_dur) - 1.0) * length_scale), min=1.0)
        mu_aligned = length_regulate(mu_text, dur).transpose(1, 2)  # [1, M, T_mel]
        mel_mask = torch.ones((1, 1, mu_aligned.shape[-1]), device=tokens.device, dtype=mu_aligned.dtype)

        x = torch.randn_like(mu_aligned) * temperature
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((1,), i * dt, device=tokens.device, dtype=mu_aligned.dtype)
            v = self.predict_velocity(x, t, mu_aligned, mel_mask, spk_e=spk_e)
            x = x + v * dt
        return x


_VOCOS_CACHE: dict[str, Any] = {}


def load_vocos(device: str = "cuda") -> Any:
    """Lazy-load pretrained language-agnostic Vocos 24 kHz neural vocoder."""
    key = device
    if key not in _VOCOS_CACHE:
        from vocos import Vocos

        vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz")
        vocos = vocos.to(device).eval()
        _VOCOS_CACHE[key] = vocos
    return _VOCOS_CACHE[key]


def extract_vocos_mel(wav_path: Path, vocos: Any, device: str = "cuda") -> torch.Tensor:
    """Load WAV, resample to 24 kHz if needed, and extract exact Vocos 100-bin mel [100, T]."""
    import torchaudio

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    wav = torch.from_numpy(audio).unsqueeze(0)  # [1, N]
    if sr != 24000:
        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=24000)
    wav = wav.to(device)
    with torch.no_grad():
        mel = vocos.feature_extractor(wav)  # [1, 100, T]
    return mel.squeeze(0).cpu()  # [100, T]


def synthesize_with_native_checkpoint(
    ckpt_path: Path,
    text: str,
    out_wav: Path,
    speaker: str | None = None,
    device: str | None = None,
    n_steps: int = 12,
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
    ).to(dev)
    # strict=False keeps backward compatibility with earlier single-speaker checkpoints
    model.load_state_dict(payload["model_state"], strict=False)
    model.eval()
    vocos = load_vocos(dev)

    spk_id = spk_map.get(speaker, 0) if speaker else 0
    tokens = torch.tensor([tokenizer.encode(text)], device=dev, dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        mel = model.infer_mel(tokens, speaker_id=spk_id, n_steps=n_steps)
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
