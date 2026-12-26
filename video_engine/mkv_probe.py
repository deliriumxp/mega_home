"""Быстрый разбор заголовков и блоков Matroska (MKV) без запуска ffprobe.

Читает `Info`, `Tracks` и заголовки `SimpleBlock` / `BlockGroup` всех `Cluster`, перепрыгивая полезные данные
пакетов через `seek`: наличие видео, начало видеодорожки, сдвиг/живость звука и ключевые кадры.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

_SEGMENT_IDS = {0x1F43B675, 0x1C53BB6B, 0x1254C367, 0x1654AE6B, 0x1549A966, 0x114D9B74, 0x1941A469, 0x1043A770, 0x1A45DFA3, 0x18538067}


@dataclass(frozen=True)
class SegmentProbe:
    """Метаданные видеокуска за один проход (по пакетам, без декода)."""

    has_video: bool
    video_start: float | None
    has_audio: bool | None
    keyframes: tuple[float, ...]
    codec_known: bool = True


class _BadMkv(Exception):
    pass


def _vint(f: BinaryIO, keep_marker: bool = False, max_len: int = 8) -> tuple[int, bool, int] | None:
    b0 = f.read(1)
    if not b0 or b0[0] == 0:
        return None
    first, length, mask = b0[0], 1, 0x80
    while (first & mask) == 0:
        mask >>= 1
        length += 1
        if length > max_len:
            return None
    rest = f.read(length - 1)
    if len(rest) != length - 1:
        return None
    val = first if keep_marker else (first & ~mask)
    if rest:
        val = (val << (8 * len(rest))) | int.from_bytes(rest, "big")
    return val, (False if keep_marker else val == (1 << (7 * length)) - 1), length


def _uint(f: BinaryIO, size: int) -> int:
    if size == 0:
        return 0
    if size > 8:
        raise _BadMkv
    raw = f.read(size)
    if len(raw) != size:
        raise _BadMkv
    return int.from_bytes(raw, "big")


def _children(
    f: BinaryIO, end: int, *, allow_unk: tuple[int, ...] = (), stop_ids: set[int] | None = None,
) -> Iterator[tuple[int, int, bool, int]]:
    while f.tell() < end:
        pos = f.tell()
        er = _vint(f, True, 4)
        if er is None:
            raise _BadMkv
        eid = er[0]
        if stop_ids is not None and eid in stop_ids:
            f.seek(pos)
            return
        sz = _vint(f)
        if sz is None or (sz[1] and eid not in allow_unk):
            raise _BadMkv
        size, unk, _ = sz
        cend = end if unk else f.tell() + size
        if cend > end:
            raise _BadMkv
        yield eid, size, unk, cend
        if f.tell() <= pos:
            raise _BadMkv


def _block_hdr(f: BinaryIO, size: int) -> tuple[int, int, int] | None:
    tr = _vint(f)
    if tr is None or tr[2] + 3 > size:
        return None
    hdr = f.read(3)
    return (tr[0], struct.unpack(">h", hdr[:2])[0], hdr[2]) if len(hdr) == 3 else None


def parse_mkv(path: Path, av_skew_s: float = 5.0) -> SegmentProbe | None:
    """Разобрать MKV по заголовкам блоков; при не-MKV, битом или нетипичном файле вернуть `None`."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"\x1a\x45\xdf\xa3":
                return None
            file_size = os.fstat(f.fileno()).st_size
            ebml_sz = _vint(f)
            if ebml_sz is None or ebml_sz[1] or f.tell() + ebml_sz[0] > file_size:
                return None
            f.seek(f.tell() + ebml_sz[0])
            seg_end = next((c for e, _s, _u, c in _children(f, file_size, allow_unk=(0x18538067,)) if e == 0x18538067 or f.seek(c) < 0), None)
            if seg_end is None:
                return None
            timescale, tracks_seen = 1_000_000, False
            video_tracks, audio_tracks = set[int](), set[int]()
            v_min: float | None = None
            keyframes: list[float] = []
            a_first = a_min = a_max = None
            a_count = 0

            def record_pkt(tno: int, ts_ticks: int, key: bool) -> None:
                nonlocal v_min, a_first, a_min, a_max, a_count
                pts = ts_ticks * timescale / 1e9
                if tno in video_tracks:
                    v_min = pts if v_min is None or pts < v_min else v_min
                    if key:
                        keyframes.append(pts)
                elif tno in audio_tracks:
                    a_first = pts if a_first is None else a_first
                    a_min = pts if a_min is None or pts < a_min else a_min
                    a_max = pts if a_max is None or pts > a_max else a_max
                    a_count += 1

            for eid, _sz, unk, cend in _children(f, seg_end, allow_unk=(0x1F43B675,)):
                if eid == 0x1549A966:  # Info
                    if v_min is not None:
                        return None
                    for iid, isz, _u, icend in _children(f, cend):
                        if iid == 0x2AD7B1:
                            timescale = _uint(f, isz) or timescale
                        else:
                            f.seek(icend)
                elif eid == 0x1654AE6B:  # Tracks
                    for tid, _ts, _u, tcend in _children(f, cend):
                        if tid != 0xAE:
                            f.seek(tcend)
                            continue
                        tno = ttype = None
                        for fid, fsz, _u2, fcend in _children(f, tcend):
                            if fid == 0xD7:
                                tno = _uint(f, fsz)
                            elif fid == 0x83:
                                ttype = _uint(f, fsz)
                            else:
                                f.seek(fcend)
                        if tno is not None and ttype in (1, 2):
                            (video_tracks if ttype == 1 else audio_tracks).add(tno)
                    tracks_seen = True
                elif eid == 0x1F43B675:  # Cluster
                    if not tracks_seen:
                        return None
                    cluster_ts = 0
                    for cid, csz, _u, sub_end in _children(f, cend, stop_ids=_SEGMENT_IDS if unk else None):
                        if cid == 0xE7:
                            cluster_ts = _uint(f, csz) or 0
                        elif cid == 0xA3:  # SimpleBlock
                            hdr = _block_hdr(f, csz)
                            if hdr is None:
                                return None
                            record_pkt(hdr[0], cluster_ts + hdr[1], bool(hdr[2] & 0x80))
                            f.seek(sub_end)
                        elif cid == 0xA0:  # BlockGroup
                            blk_tno, blk_ts, has_ref = None, 0, False
                            for bid, bsz, _u2, bend in _children(f, sub_end):
                                if bid == 0xA1:
                                    hdr = _block_hdr(f, bsz)
                                    if hdr is None:
                                        return None
                                    blk_tno, blk_ts = hdr[0], cluster_ts + hdr[1]
                                elif bid == 0xFB:
                                    has_ref = True
                                f.seek(bend)
                            if blk_tno is not None:
                                record_pkt(blk_tno, blk_ts, not has_ref)
                        else:
                            f.seek(sub_end)
                else:
                    f.seek(cend)

            if not tracks_seen or v_min is None:
                return None
            has_a = (
                bool(a_count and a_max is not None and a_min is not None and a_first is not None
                     and not (a_count > 1 and a_max <= a_min) and abs(a_first - v_min) <= av_skew_s)
            )
            return SegmentProbe(True, v_min, has_a, tuple(sorted(keyframes)), True)
    except (OSError, _BadMkv):
        return None
