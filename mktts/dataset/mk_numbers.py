from __future__ import annotations

import re

_UNITS = [
    "нула", "еден", "два", "три", "четири", "пет", "шест", "седум", "осум", "девет",
    "десет", "единаесет", "дванаесет", "тринаесет", "четиринаесет", "петнаесет",
    "шеснаесет", "седумнаесет", "осумнаесет", "деветнаесет",
]

_UNITS_FEM = list(_UNITS)
_UNITS_FEM[1] = "една"
_UNITS_FEM[2] = "две"

_TENS = [
    "", "", "дваесет", "триесет", "четириесет", "педесет",
    "шеесет", "седумдесет", "осумдесет", "деведесет",
]

_HUNDREDS = [
    "", "сто", "двесте", "триста", "четиристотини", "петстотини",
    "шестотини", "седумстотини", "осумстотини", "деветстотини",
]

# Match thousands-grouped ints (e.g. 4,000 or 1.000.000), decimals (3.5 / 3,5), or plain ints with optional %
_NUM_RE = re.compile(
    r"(?<![A-Za-zА-Ша-шЃѓЌќЅѕЉљЊњЏџЈј])"
    r"(-?)"
    r"(\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(%?)"
)


def _below_1000(n: int, feminine: bool = False) -> str:
    if n == 0:
        return ""
    units = _UNITS_FEM if feminine else _UNITS
    parts: list[str] = []
    h = n // 100
    rem = n % 100
    if h > 0:
        parts.append(_HUNDREDS[h])
    if rem > 0:
        if rem < 20:
            if h > 0:
                parts.append("и")
            parts.append(units[rem])
        else:
            t = rem // 10
            u = rem % 10
            parts.append(_TENS[t])
            if u > 0:
                parts.append("и")
                parts.append(units[u])
    return " ".join(parts)


def int_to_mk_words(n: int) -> str:
    """Convert an integer to natural Macedonian Cyrillic words."""
    if n < 0:
        return "минус " + int_to_mk_words(-n)
    if n == 0:
        return "нула"
    if n >= 1_000_000_000:
        # Very large numbers: read digit-by-digit
        return " ".join(_UNITS[int(d)] for d in str(n))

    parts: list[str] = []
    millions = n // 1_000_000
    rem = n % 1_000_000
    thousands = rem // 1000
    rest = rem % 1000

    if millions > 0:
        if millions == 1:
            parts.append("еден милион")
        else:
            parts.append(_below_1000(millions, feminine=False))
            parts.append("милион" if (millions % 10 == 1 and millions % 100 != 11) else "милиони")

    if thousands > 0:
        if thousands == 1:
            parts.append("илјада")
        else:
            parts.append(_below_1000(thousands, feminine=True))
            parts.append("илјада" if (thousands % 10 == 1 and thousands % 100 != 11) else "илјади")

    if rest > 0:
        if parts and rest < 20:
            parts.append("и")
        parts.append(_below_1000(rest, feminine=False))

    return " ".join(p for p in parts if p)


def normalize_mk_numbers(text: str) -> str:
    """Expand digits, thousands-separated numbers, decimals, and percentages into Macedonian words."""
    if not any(ch.isdigit() for ch in text):
        return text

    def _replace(match: re.Match[str]) -> str:
        sign, num_str, pct = match.groups()
        prefix = "минус " if sign == "-" else ""
        suffix = " проценти" if pct == "%" else ""

        # Thousands-grouped integer like 4,000 or 1.250.000
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", num_str):
            val = int(re.sub(r"[.,]", "", num_str))
            return prefix + int_to_mk_words(val) + suffix

        # Decimal like 3.5 or 3,14
        if "." in num_str or "," in num_str:
            sep = "." if "." in num_str else ","
            whole_s, frac_s = num_str.split(sep, 1)
            whole_w = int_to_mk_words(int(whole_s))
            if len(frac_s) <= 2 and frac_s.lstrip("0"):
                frac_w = int_to_mk_words(int(frac_s))
            else:
                frac_w = " ".join(_UNITS[int(d)] for d in frac_s)
            return f"{prefix}{whole_w} запирка {frac_w}{suffix}"

        val = int(num_str)
        return prefix + int_to_mk_words(val) + suffix

    return _NUM_RE.sub(_replace, text)
