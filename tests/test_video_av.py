"""Тесты адаптивного декодера PyAV (`core/video_av.py`), `y_to_motion` и ленивого `LatestFrame`."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mega_home.core import latest_frame, motion, native_nn, recorder_preview, video_av
from mega_home.core.video_reader import ReaderSpec


def test_tune_of_bounds_and_disable() -> None:
    assert video_av.tune_of(None).enabled is True
    assert video_av.tune_of({"adaptive": False}).enabled is False
    t = video_av.tune_of({
        "adaptive": {
            "idleAfterSec": 999,
            "warmupSec": 0.1,
            "pSpikeRatio": 3.2,
            "pSpikeHits": 4,
            "cbrGopSec": 5.0,
        },
    })
    assert t.enabled is True
    assert t.idle_after_s == 60.0
    assert t.warmup_s == 1.0
    assert t.spike_ratio == pytest.approx(3.2)
    assert t.spike_hits == 4
    assert t.cbr_gop_s == 5.0


def test_adaptive_gate_warmup_sleep_and_p_spike_wake() -> None:
    tune = video_av.tune_of({"adaptive": {"warmupSec": 2.0, "idleAfterSec": 3.0, "wakeHoldSec": 4.0, "pSpikeHits": 2}})
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    # Прогрев: остаёмся ACTIVE и набираем базу тихих P-пакетов (~200 Б).
    assert gate.on_packet(True, 12_000, 0.0) == "decode"
    for i in range(1, 20):
        assert gate.on_packet(False, 180 + (i % 5) * 15, i * 0.1) == "decode"
    # После warmup_s на очередном I-кадре переходим в IDLE.
    assert gate.on_packet(True, 12_000, 2.5) == "decode_key"
    assert gate.active is False
    assert gate.on_packet(False, 200, 2.6) == "skip"
    # Одиночный выброс сбрасывается тихим пакетом.
    assert gate.on_packet(False, 2_500, 2.7) == "skip"
    assert gate.on_packet(False, 210, 2.8) == "skip"
    assert gate.active is False
    # Два подряд крупных P-пакета — пробуждение с прокруткой GOP.
    assert gate.on_packet(False, 2_200, 2.9) == "skip"
    assert gate.on_packet(False, 2_400, 3.0) == "wake_gop"
    assert gate.active is True
    # Пока держится wake_hold_s (4 с) — остаёмся в ACTIVE.
    assert gate.on_packet(False, 200, 5.0) == "decode"
    # После wake_hold_s засыпаем обратно.
    assert gate.on_packet(False, 200, 7.5) == "skip"
    assert gate.active is False


def test_adaptive_gate_long_gop_flat_cbr_stays_active() -> None:
    tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "cbrGopSec": 3.0}})
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    # Длинный GOP = 6 с и плоский CBR (все P-пакеты ровно 3000 Б).
    assert gate.on_packet(True, 20_000, 0.0) == "decode"
    for i in range(1, 50):
        gate.on_packet(False, 3_000, i * 0.1)
    assert gate.cbr_flat is True
    assert gate.on_packet(True, 20_000, 6.0) == "decode"
    assert gate.gop_s == pytest.approx(6.0)
    # Несмотря на тишину и прошедший warmup, длинный GOP + плоский CBR не засыпает.
    assert gate.on_packet(False, 3_000, 8.0) == "decode"
    assert gate.active is True


def test_adaptive_gate_busy_wakes_and_keyframes_only() -> None:
    tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0}})
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    gate.on_packet(True, 10_000, 0.0)
    gate.on_packet(True, 10_000, 2.0)
    assert gate.active is False
    assert gate.on_packet(False, 100, 2.2, motion_active=True) == "wake_gop"
    assert gate.active is True

    kf = video_av.AdaptiveGate(tune, keyframes_only=True, start_at=0.0)
    assert kf.on_packet(True, 10_000, 0.0) == "decode_key"
    assert kf.on_packet(False, 9_000, 0.1, motion_active=True) == "skip"


def test_native_y_to_motion_stride_and_accuracy() -> None:
    eng = native_nn.get_engine()
    if eng is None:
        pytest.skip("нативный _megann недоступен")
    w, h, stride = 704, 576, 768
    yy, xx = np.mgrid[0:h, 0:w]
    y_clean = ((xx * 255 // w + yy * 255 // h) // 2).astype(np.uint8)
    # Заполняем поля stride мусором (255), чтобы убедиться, что stride не протекает.
    padded = np.full((h, stride), 255, dtype=np.uint8)
    padded[:, :w] = y_clean
    raw = eng.y_to_motion(np, np.ascontiguousarray(padded), w, h, stride)
    assert len(raw) == motion.FRAME
    out = np.frombuffer(raw, dtype=np.uint8).reshape(motion.HEIGHT, motion.WIDTH)
    # Сравнение с эталоном (билинейное сжатие + boxblur 3×3) на ровном градиенте.
    assert abs(float(out[0, 0]) - float(y_clean[0, 0])) <= 3.0
    assert abs(float(out[-1, -1]) - float(y_clean[-1, -1])) <= 3.0
    assert abs(float(out[motion.HEIGHT // 2, motion.WIDTH // 2]) - 127.5) <= 2.0


def test_latest_frame_put_lazy_and_at() -> None:
    lf = latest_frame.LatestFrame()
    assert lf.at() is None
    calls = 0

    def enc() -> bytes:
        nonlocal calls
        calls += 1
        return b"\xff\xd8lazy\xff\xd9"

    lf.put_lazy(enc)
    # `at()` возвращает метку времени без сжатия JPEG.
    assert lf.at() is not None
    assert calls == 0
    shot = lf.jpeg()
    assert shot is not None and shot[0] == b"\xff\xd8lazy\xff\xd9"
    assert calls == 1
    # Повторный вызов отдаёт кэш без повторного сжатия.
    assert lf.jpeg() == shot
    assert calls == 1

    # Отказ нового ленивого энкодера сохраняет последний удачный JPEG.
    def broken() -> bytes:
        raise RuntimeError("boom")

    lf.put_lazy(broken)
    fallback = lf.jpeg()
    assert fallback is not None and fallback[0] == b"\xff\xd8lazy\xff\xd9"


def test_av_reader_idle_skip_and_wake_gop_replay(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Проверка полного цикла `AvReader` на подставном `av`: пропуск P-пакетов в покое и прокрутка GOP при всплеске."""

    class _FakePlane:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.line_size = arr.shape[1]
            self.__array_interface__ = arr.__array_interface__

        def __bytes__(self) -> bytes:
            return self._arr.tobytes()

    class _FakeFrame:
        def __init__(self, val: int, w: int = 704, h: int = 576) -> None:
            self.val, self.width, self.height = val, w, h
            self.planes = [_FakePlane(np.full((h, w), val, dtype=np.uint8))]
            self.reformats: list[tuple[int, int, str]] = []

        def reformat(self, *, width: int, height: int, format: str) -> Any:
            self.reformats.append((width, height, format))
            arr = np.full((height, width, 3), self.val, dtype=np.uint8)
            return types.SimpleNamespace(to_ndarray=lambda: arr)

    class _FakePkt:
        def __init__(self, idx: int, is_key: bool, size: int) -> None:
            self.idx, self.dts, self.is_keyframe, self.size = idx, idx, is_key, size

    decoded_ids: list[int] = []
    skip_modes: list[str] = []

    class _FakeCC:
        def __init__(self) -> None:
            self.thread_count = 0
            self.options: dict[str, str] = {}
            self._skip = ""

        @property
        def skip_frame(self) -> str:
            return self._skip

        @skip_frame.setter
        def skip_frame(self, val: str) -> None:
            self._skip = val
            skip_modes.append(val)

        def decode(self, pkt: _FakePkt) -> list[_FakeFrame]:
            decoded_ids.append(pkt.idx)
            return [_FakeFrame((pkt.idx * 10) % 250)]

    # Поток: warmup (I0 + 10 тихих P1..P10), затем I11 переводит в IDLE, тихие P12..P14 пропускаются,
    # затем всплеск P15..P16 пробуждает (`wake_gop`) и прокручивает P12..P16!
    packets = [
        _FakePkt(0, True, 12_000),
        *[_FakePkt(i, False, 150) for i in range(1, 11)],
        _FakePkt(11, True, 12_000),
        _FakePkt(12, False, 150),
        _FakePkt(13, False, 160),
        _FakePkt(14, False, 155),
        _FakePkt(15, False, 3_000),
        _FakePkt(16, False, 3_200),
    ]
    fake_time = [0.0]

    def next_mono() -> float:
        return fake_time[0]

    class _FakeContainer:
        def __init__(self) -> None:
            self.cc = _FakeCC()
            self.streams = types.SimpleNamespace(video=[types.SimpleNamespace(codec_context=self.cc)])
            self.closed = False

        def demux(self, _st: Any) -> Any:
            for idx, pkt in enumerate(packets):
                # После 10-го пакета перескакиваем warmup (1.0 с).
                fake_time[0] = 0.05 * idx if idx <= 10 else 2.0 + 0.05 * (idx - 10)
                yield pkt

        def close(self) -> None:
            self.closed = True

    fake_av = types.SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer())
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setattr(video_av.time, "monotonic", next_mono)

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        spec = ReaderSpec(
            key="sub", stream="cam1_sub", record_dir=None, detect_fps=5.0,
            person_width=640, person_ratio=2, preview_dir=None, latest=True, keyframes_only=False,
        )
        got_motion: list[tuple[bytes, Any]] = []
        got_latest: list[Any] = []
        prog = [0]
        tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "pSpikeHits": 2}})
        reader = video_av.AvReader(
            spec, recorder_preview.PreviewTune(), tune,
            load_key="cam:1:sub", loop=loop, np=np,
            on_motion_frame=lambda g, b: got_motion.append((g, b)),
            on_latest=lambda fn: got_latest.append(fn),
            on_progress=lambda: prog.__setitem__(0, prog[0] + 1),
        )
        reader.start()
        await asyncio.wait_for(reader.done.wait(), timeout=5.0)
        reader.join(2.0)
        # `skip_frame` всегда NONREF (I-кадр остаётся в DPB для прокрутки GOP).
        assert skip_modes == ["NONREF"]
        # P12..P15 НЕ декодировались по одному в IDLE — они прокрутились только при wake_gop на P16!
        assert decoded_ids == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        # Проверим, что после I11 был получен кадр движения + крупный 16:9 кадр `640×360`!
        assert any(b is not None and b.shape == (360, 640, 3) for _, b in got_motion)
        assert len(got_latest) >= 2
        assert prog[0] >= 1

    asyncio.run(_run())


def test_av_reader_mid_gop_sleep_не_теряет_первый_p_пакет_при_wake_gop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Переход ACTIVE → IDLE посреди GOP (после декодированного I-кадра) не должен терять первый пропущенный P-пакет."""

    class _FakePlane:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.line_size = arr.shape[1]
            self.__array_interface__ = arr.__array_interface__

    class _FakeFrame:
        def __init__(self, val: int, w: int = 320, h: int = 180) -> None:
            self.val, self.width, self.height = val, w, h
            self.planes = [_FakePlane(np.full((h, w), val, dtype=np.uint8))]

        def reformat(self, *, width: int, height: int, format: str) -> Any:
            return types.SimpleNamespace(to_ndarray=lambda: np.full((height, width, 3), self.val, dtype=np.uint8))

    class _FakePkt:
        def __init__(self, idx: int, is_key: bool, size: int) -> None:
            self.idx, self.dts, self.is_keyframe, self.size = idx, idx, is_key, size

    decoded_ids: list[int] = []

    class _FakeCC:
        def __init__(self) -> None:
            self.thread_count = 0
            self.options: dict[str, str] = {}
            self.skip_frame = ""

        def decode(self, pkt: _FakePkt) -> list[_FakeFrame]:
            decoded_ids.append(pkt.idx)
            return [_FakeFrame(pkt.idx * 5)]

    # I0 + P1..P9 в warmup (0..0.9 с), I10 в 0.95 с (ещё ACTIVE, измеряет gop_s), затем в 2.0 с P11 переводит
    # в IDLE посреди GOP (gop_buf был пуст!), P12..P13 пропускаются, затем P14..P15 будят `wake_gop`.
    packets = [
        (_FakePkt(0, True, 10_000), 0.0),
        *[(_FakePkt(i, False, 150), 0.08 * i) for i in range(1, 10)],
        (_FakePkt(10, True, 10_000), 0.95),
        (_FakePkt(11, False, 150), 2.0),
        (_FakePkt(12, False, 150), 2.05),
        (_FakePkt(13, False, 2_500), 2.10),
        (_FakePkt(14, False, 2_600), 2.15),
    ]
    fake_time = [0.0]

    class _FakeContainer:
        def __init__(self) -> None:
            self.cc = _FakeCC()
            self.streams = types.SimpleNamespace(video=[types.SimpleNamespace(codec_context=self.cc)])

        def demux(self, _st: Any) -> Any:
            for pkt, ts in packets:
                fake_time[0] = ts
                yield pkt

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer()))
    monkeypatch.setattr(video_av.time, "monotonic", lambda: fake_time[0])

    async def _run() -> None:
        spec = ReaderSpec(
            key="sub", stream="cam1_sub", record_dir=None, detect_fps=5.0,
            person_width=None, person_ratio=1, preview_dir=None, latest=False, keyframes_only=False,
        )
        tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "pSpikeHits": 2}})
        reader = video_av.AvReader(
            spec, recorder_preview.PreviewTune(), tune,
            load_key="cam:1:sub", loop=asyncio.get_running_loop(), np=np,
            on_motion_frame=lambda _g, _b: None, on_latest=None, on_progress=lambda: None,
        )
        reader.start()
        await asyncio.wait_for(reader.done.wait(), timeout=5.0)
        reader.join(2.0)
        # Ни один P-пакет (включая P11, ставший первым в gop_buf после перехода ACTIVE→IDLE) не пропущен!
        assert decoded_ids == list(range(15))

    asyncio.run(_run())
