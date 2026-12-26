"""Декодер OCR, справочник регионов РФ (ГОСТ Р 50577), автоконтраст и посимвольное голосование.

Работает на чистом numpy + Pillow (без OpenCV и `homeassistant.*`), используется из `plate.py` и `plate_watch.py`.
"""

from __future__ import annotations

import math
from typing import Any

LAT_TO_CYR = str.maketrans("ABEKMHOPCTYX", "АВЕКМНОРСТУХ")
_DIGITS = "0123456789"
LAT_SLOTS = ("ABEKMHOPCTYX", _DIGITS, _DIGITS, _DIGITS, "ABEKMHOPCTYX", "ABEKMHOPCTYX", _DIGITS, _DIGITS, _DIGITS + "_")
_CYR_SLOTS = ("АВЕКМНОРСТУХ", _DIGITS, _DIGITS, _DIGITS, "АВЕКМНОРСТУХ", "АВЕКМНОРСТУХ", _DIGITS, _DIGITS, _DIGITS + "_")

# Полный актуальный справочник действующих 2- и 3-значных кодов регионов РФ (Приказ МВД № 766, ГОСТ Р 50577).
VALID_REGIONS: frozenset[str] = frozenset(
    {f"{i:02d}" for i in range(1, 100)}
    | {
        "102", "111", "113", "116", "121", "122", "123", "124", "125", "126",
        "134", "136", "138", "139", "142", "147", "150", "152", "154", "159",
        "161", "163", "164", "169", "173", "174", "177", "178", "180", "181",
        "182", "184", "185", "186", "188", "190", "192", "193", "196", "197",
        "198", "199", "222", "224", "250", "252", "261", "277", "299", "323",
        "550", "702", "716", "722", "725", "750", "761", "763", "774", "777",
        "778", "790", "797", "799", "977",
    }
)
_SORTED_REGIONS: tuple[str, ...] = tuple(sorted(VALID_REGIONS))
_REGION_IDX_CACHE: dict[str, tuple[tuple[str, int, int, int], ...]] = {}
_LOG_FLOOR = math.log(1e-7)


def is_valid_region(code: str) -> bool:
    return code in VALID_REGIONS


def _region_table(alpha: str) -> tuple[tuple[str, int, int, int], ...]:
    cached = _REGION_IDX_CACHE.get(alpha)
    if cached is not None:
        return cached
    blank_i = alpha.index("_")
    dmap = {ch: alpha.index(ch) for ch in _DIGITS}
    table = tuple(
        (code, dmap[code[0]], dmap[code[1]], blank_i if len(code) == 2 else dmap[code[2]])
        for code in _SORTED_REGIONS
    )
    _REGION_IDX_CACHE[alpha] = table
    return table


def _softmax(np: Any, x: Any) -> Any:
    ex = np.exp(x - x.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


def run_cct(np: Any, cct: dict[str, Any], feat: Any) -> Any:
    """Голова CCT-XS (4 блока трансформера + 9 слотов кросс-внимания) → матрица вероятностей `(9, 37)`."""
    tok = feat.transpose(1, 2, 0).reshape(-1, 64) + cct["pos"]
    for i in range(int(cct["blocks"])):
        p = f"b{i}_"
        h = np.tanh(tok * cct[f"{p}a1"]) * cct[f"{p}g1"] + cct[f"{p}bt1"]
        q, k, v = np.split(h @ cct[f"{p}qkv_w"] + cct[f"{p}qkv_b"], 3, axis=-1)
        tok = tok + (_softmax(np, (q @ k.T) * np.float32(0.125)) @ v) @ cct[f"{p}po_w"] + cct[f"{p}po_b"]
        h = np.tanh(tok * cct[f"{p}a2"]) * cct[f"{p}g2"] + cct[f"{p}bt2"]
        tok = tok + np.maximum(np.maximum(h @ cct[f"{p}f1_w"] + cct[f"{p}f1_b"], 0.0) @ cct[f"{p}f2_w"] + cct[f"{p}f2_b"], 0.0)
    k_raw, v_raw = np.split(tok @ cct["tr_kv_w"] + cct["tr_kv_b"], 2, axis=-1)
    k = k_raw.reshape(-1, 4, 64).transpose(1, 2, 0)
    v = v_raw.reshape(-1, 4, 64).transpose(1, 0, 2)
    attn = _softmax(np, (cct["tr_q"] @ k) * np.float32(0.125))
    ctx = (attn @ v).transpose(1, 0, 2).reshape(9, 256)
    return _softmax(np, (ctx @ cct["tr_o_w"] + cct["tr_o_b"]) @ cct["hd_w"] + cct["hd_b"])


def decode_probs(np: Any, probs: Any, alpha: str, *, check_region: bool = True) -> tuple[str, float, float]:
    """Декодировать матрицу `(9, len(alpha))` с выбором наилучшего валидного региона РФ."""
    blank_i = alpha.index("_")
    if int((probs.argmax(axis=-1) == blank_i).sum()) >= 3:
        return "", 0.0, 0.0
    chars: list[str] = []
    ps: list[float] = []
    for si in range(6):
        bi = max((alpha.index(c) for c in LAT_SLOTS[si]), key=lambda ii: probs[si, ii])
        chars.append(alpha[bi].translate(LAT_TO_CYR))
        ps.append(float(probs[si, bi]))
    if not check_region:
        for si in range(6, 9):
            bi = max((alpha.index(c) for c in LAT_SLOTS[si]), key=lambda ii: probs[si, ii])
            if alpha[bi] != "_":
                chars.append(alpha[bi])
                ps.append(float(probs[si, bi]))
        return ("".join(chars), sum(ps) / len(ps), min(ps)) if len(chars) >= 8 else ("", 0.0, 0.0)
    logp = np.log(np.maximum(probs[6:9], np.float32(1e-7)))
    best_code = ""
    best_ll = -1e18
    best_idx = (0, 0, 0)
    for code, i6, i7, i8 in _region_table(alpha):
        ll = float(logp[0, i6] + logp[1, i7] + logp[2, i8])
        if ll > best_ll:
            best_ll, best_code, best_idx = ll, code, (i6, i7, i8)
    i6, i7, i8 = best_idx
    ps.extend((float(probs[6, i6]), float(probs[7, i7])))
    if len(best_code) == 3:
        ps.append(float(probs[8, i8]))
    return "".join(chars) + best_code, sum(ps) / len(ps), min(ps)


def compact_slot_probs(probs: Any, alpha: str, top_k: int = 3) -> list[list[tuple[str, float]]]:
    """Топ-K `(символ_кириллицы, вероятность)` по каждому из 9 слотов для межкадрового голосования."""
    out: list[list[tuple[str, float]]] = []
    for si, allowed in enumerate(LAT_SLOTS):
        cands = [(alpha[ii].translate(LAT_TO_CYR), float(probs[si, ii])) for ii in (alpha.index(c) for c in allowed)]
        cands.sort(key=lambda it: -it[1])
        out.append([(ch, round(p, 4)) for ch, p in cands[:top_k]])
    return out


class SlotVoter:
    """Накопитель взвешенных log-вероятностей по 9 слотам номера без зависимости от numpy."""

    def __init__(self) -> None:
        self.total_w: float = 0.0
        self._floor: list[float] = [0.0] * 9
        self._delta: list[dict[str, float]] = [{} for _ in range(9)]

    def add(self, slot_probs: list[list[tuple[str, float]]], weight: float) -> None:
        if len(slot_probs) != 9:
            return
        w = max(0.1, float(weight))
        self.total_w += w
        for si, items in enumerate(slot_probs):
            if not items:
                continue
            rem = max(0.005, (1.0 - sum(float(p) for _, p in items)) / max(len(_CYR_SLOTS[si]) - len(items), 1))
            fl = math.log(rem)
            self._floor[si] += w * fl
            d = self._delta[si]
            for ch, p in items:
                lp = math.log(max(float(p), 1e-6))
                d[ch] = d.get(ch, 0.0) + w * (lp - fl)

    def decode(self, *, check_region: bool = True) -> tuple[str, float, float]:
        if self.total_w <= 0.0:
            return "", 0.0, 0.0
        inv_w = 1.0 / self.total_w

        def slot_lp(si: int, ch: str) -> float:
            return self._floor[si] + self._delta[si].get(ch, 0.0)

        chars: list[str] = []
        ps: list[float] = []
        for si in range(6):
            d = self._delta[si]
            pool = d.keys() if d else _CYR_SLOTS[si]
            best_ch = max(pool, key=lambda c: slot_lp(si, c))
            chars.append(best_ch)
            ps.append(math.exp(max(slot_lp(si, best_ch) * inv_w, _LOG_FLOOR)))

        if not check_region:
            for si in range(6, 9):
                d = self._delta[si]
                pool = d.keys() if d else _CYR_SLOTS[si]
                best_ch = max(pool, key=lambda c: slot_lp(si, c))
                if best_ch != "_":
                    chars.append(best_ch)
                    ps.append(math.exp(max(slot_lp(si, best_ch) * inv_w, _LOG_FLOOR)))
            return ("".join(chars), sum(ps) / len(ps), min(ps)) if len(chars) >= 8 else ("", 0.0, 0.0)

        best_code = ""
        best_ll = -1e18
        for code in _SORTED_REGIONS:
            c2 = "_" if len(code) == 2 else code[2]
            ll = slot_lp(6, code[0]) + slot_lp(7, code[1]) + slot_lp(8, c2)
            if ll > best_ll:
                best_ll, best_code = ll, code
        ps.append(math.exp(max(slot_lp(6, best_code[0]) * inv_w, _LOG_FLOOR)))
        ps.append(math.exp(max(slot_lp(7, best_code[1]) * inv_w, _LOG_FLOOR)))
        if len(best_code) == 3:
            ps.append(math.exp(max(slot_lp(8, best_code[2]) * inv_w, _LOG_FLOOR)))
        return "".join(chars) + best_code, sum(ps) / len(ps), min(ps)


def auto_contrast_rgb(np: Any, arr_u8: Any) -> Any | None:
    """Мягкое перцентильное растяжение только для тёмных/низкоконтрастных кропов (дневные не трогает)."""
    sub = arr_u8[::2, ::2]
    if sub.size < 16:
        return None
    gray = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
    p2, p98 = np.percentile(gray, (2.0, 98.0))
    span = float(p98 - p2)
    if (span >= 135.0 and p98 >= 150.0 and p2 <= 90.0) or span < 8.0:
        return None
    out = np.clip((arr_u8.astype(np.float32) - float(p2)) * (255.0 / span), 0.0, 255.0)
    if float(out.mean()) < 95.0:
        out = np.power(out * np.float32(1.0 / 255.0), np.float32(0.72)) * np.float32(255.0)
    return out.astype(np.uint8)


def crop_quality(np: Any, arr_u8: Any, crop_w: float) -> float:
    """Оценка качества выреза (чёткость градиента × ширина) для взвешивания голосов между кадрами."""
    if arr_u8.shape[0] < 4 or arr_u8.shape[1] < 4:
        return 0.25
    g = (0.299 * arr_u8[..., 0] + 0.587 * arr_u8[..., 1] + 0.114 * arr_u8[..., 2]).astype(np.float32)
    sharp = float(np.abs(g[:, 1:] - g[:, :-1]).mean() + np.abs(g[1:, :] - g[:-1, :]).mean()) / 32.0
    width_w = min(max(float(crop_w) / 80.0, 0.35), 2.0)
    return max(0.2, min(sharp, 2.5) * width_w)


def read_plate_detail(
    np: Any,
    ocr_model: dict[str, Any],
    run_graph_fn: Any,
    img_rgb: Any,
    box: tuple[float, float, float, float],
    *,
    auto_contrast: bool = True,
    check_region: bool = True,
    fast_thr: float = 0.85,
) -> tuple[str, float, float, list[list[tuple[str, float]]], float]:
    """Прочитать номер и вернуть `(номер, mean_sc, min_sc, slotProbs, quality)`."""
    from PIL import Image  # noqa: PLC0415

    w, h = img_rgb.size
    x0, y0, x1, y1 = box
    cct = ocr_model["cct"]
    alpha = str(cct["alphabet"])
    px, py = (x1 - x0) * 0.05, (y1 - y0) * 0.08
    crop = img_rgb.crop((max(0.0, x0 - px), max(0.0, y0 - py), min(float(w), x1 + px), min(float(h), y1 + py)))
    resamp = getattr(Image, "Resampling", Image).BILINEAR
    cw, ch = int(cct["w"]), int(cct["h"])

    def _eval(pil_img: Any) -> tuple[str, float, float, Any]:
        arr = np.ascontiguousarray(np.asarray(pil_img.resize((cw, ch), resamp), dtype=np.float32).transpose(2, 0, 1) * np.float32(1.0 / 255.0))
        probs = run_cct(np, cct, run_graph_fn(np, ocr_model, arr)[0])
        num, msc, minsc = decode_probs(np, probs, alpha, check_region=check_region)
        return num, msc, minsc, probs

    arr_u8 = np.asarray(crop, dtype=np.uint8)
    quality = crop_quality(np, arr_u8, x1 - x0)
    work_crop = crop
    if auto_contrast:
        enh = auto_contrast_rgb(np, arr_u8)
        if enh is not None:
            work_crop = Image.fromarray(enh, "RGB")

    num, msc, minsc, probs = _eval(work_crop)
    if auto_contrast and work_crop is not crop and msc < fast_thr:
        n0, m0, mn0, p0 = _eval(crop)
        if m0 > msc:
            num, msc, minsc, probs = n0, m0, mn0, p0
    slots = compact_slot_probs(probs, alpha) if num else []
    return num, msc, minsc, slots, quality
