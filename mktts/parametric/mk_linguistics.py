from __future__ import annotations

import numpy as np

from ..dataset.mk_numbers import normalize_mk_numbers
from ..training.native_engine import MacedonianTokenizer

MK_VOWELS = set("аеиоу")
LING_DIM = 6


def _mark_word_stress(word: str) -> list[float]:
    """
    Macedonian antepenultimate stress rule (standard FEEIT/RHVoice linguistic rule):
      - 1-syllable word: vowel stressed
      - 2-syllable word: 1st syllable stressed
      - 3+ syllable word: 3rd syllable from the end stressed
    """
    vowel_positions = [i for i, ch in enumerate(word) if ch in MK_VOWELS]
    # Handle syllabic 'р' when no standard vowel exists (e.g. 'прст', 'крв', 'смрт')
    if not vowel_positions:
        vowel_positions = [i for i, ch in enumerate(word) if ch == "р"]
    flags = [0.0] * len(word)
    if not vowel_positions:
        return flags
    if len(vowel_positions) >= 3:
        stressed_idx = vowel_positions[-3]
    else:
        stressed_idx = vowel_positions[0]
    flags[stressed_idx] = 1.0
    return flags


def extract_mk_linguistic_features(text: str, tokenizer: MacedonianTokenizer) -> tuple[list[int], np.ndarray]:
    """
    Convert Macedonian Cyrillic text into:
      - token_ids: [T]
      - ling_feats: [T, 6] float32 array of FEEIT/RHVoice-style linguistic context features:
          [is_stressed, is_vowel, pos_in_word, pos_in_sentence, word_len_norm, punct_cue]
    """
    norm = normalize_mk_numbers(text).lower().strip()
    token_ids = [tokenizer.BOS_ID]
    feats: list[list[float]] = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]  # BOS

    # Split into words while preserving punctuation and spaces
    n_chars = max(1, len(norm))
    i = 0
    while i < len(norm):
        ch = norm[i]
        if ch.isalpha():
            j = i
            while j < len(norm) and norm[j].isalpha():
                j += 1
            word = norm[i:j]
            stress = _mark_word_stress(word)
            wlen = len(word)
            # Check trailing punctuation cue after this word
            punct_cue = 0.0
            if j < len(norm):
                nxt = norm[j]
                if nxt == "?":
                    punct_cue = 1.0
                elif nxt in ".!":
                    punct_cue = 0.7
                elif nxt in ",;:":
                    punct_cue = 0.4
            for k, c in enumerate(word):
                token_ids.append(tokenizer.char_to_id.get(c, tokenizer.UNK_ID))
                feats.append(
                    [
                        stress[k],
                        1.0 if c in MK_VOWELS else 0.0,
                        k / max(1.0, wlen - 1.0),
                        (i + k) / n_chars,
                        min(1.0, wlen / 12.0),
                        punct_cue if k == wlen - 1 else 0.0,
                    ]
                )
            i = j
        else:
            token_ids.append(tokenizer.char_to_id.get(ch, tokenizer.UNK_ID))
            p_val = 1.0 if ch == "?" else (0.7 if ch in ".!" else (0.4 if ch in ",;:" else 0.0))
            feats.append([0.0, 0.0, 0.0, i / n_chars, 0.0, p_val])
            i += 1

    token_ids.append(tokenizer.EOS_ID)
    feats.append([0.0, 0.0, 1.0, 1.0, 0.0, 0.7])  # EOS
    return token_ids, np.asarray(feats, dtype=np.float32)
