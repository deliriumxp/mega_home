"""Тесты адаптивного декодера PyAV (`core/video_av.py`), `y_to_motion` и ленивого `LatestFrame`."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mega_home.core import latest_frame, motion, native_nn, person, recorder_preview, video_av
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

        def demux(self, _st: Any = None) -> Any:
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
        tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "pSpikeHits": 2, "pSpikeMinGopSec": 0.5}})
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
        # Проверим, что крупный кадр передаётся лениво (`AvFrameRef`) без вызова `reformat()` в потоке декодера,
        # а при открытии под модель ресайзится напрямую в размер входа сети (`256×144`), без промежуточного `640×360`!
        refs = [b for _, b in got_motion if b is not None]
        assert refs and all(isinstance(r, video_av.AvFrameRef) and r.frame.reformats == [] for r in refs)
        small, ow, oh, is_pil = person.open_frame(refs[0], target_size=(256, 160))
        assert (ow, oh, is_pil) == (640, 360, False) and small.shape == (144, 256, 3)
        full, fw, fh, _ = person.open_frame(refs[0])
        assert (fw, fh) == (640, 360) and full.shape == (360, 640, 3)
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

        def demux(self, _st: Any = None) -> Any:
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
        tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "pSpikeHits": 2, "pSpikeMinGopSec": 0.5}})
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


def test_adaptive_gate_не_будит_по_всплеску_p_на_коротком_gop_и_спит_в_тихом_удержании() -> None:
    tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "pSpikeHits": 2, "pSpikeMinGopSec": 2.0, "holdKeyMaxGopSec": 3.5}})
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    # Короткий GOP = 1.0 с (как у домофонной камеры).
    assert gate.on_packet(True, 10_000, 0.0) == "decode"
    for i in range(1, 10):
        gate.on_packet(False, 150, i * 0.1)
    assert gate.on_packet(True, 10_000, 1.0) == "decode_key"
    assert gate.active is False
    # Серия всплесков P-пакетов на коротком GOP не должна будить полный декод!
    for i in range(6):
        assert gate.on_packet(False, 4_000, 2.1 + i * 0.05) == "skip"
    assert gate.active is False
    # Тихое удержание (`present=True`, `motion_active=False`) на коротком GOP остаётся на ключевых кадрах.
    assert gate.on_packet(False, 200, 2.5, present=True) == "skip"
    assert gate.on_packet(True, 10_000, 3.0, present=True) == "decode_key"
    # Но живой просмотр (`watching=True`) будит немедленно.
    assert gate.on_packet(False, 200, 3.1, watching=True) == "wake_gop"
    assert gate.active is True

    # А на длинном GOP (> holdKeyMaxGopSec) `present=True` удерживает ACTIVE.
    long_gate = video_av.AdaptiveGate(tune, start_at=0.0)
    long_gate.on_packet(True, 10_000, 0.0)
    long_gate.on_packet(True, 10_000, 5.0)
    assert long_gate.active is False
    assert long_gate.on_packet(False, 200, 5.1, present=True) == "wake_gop"


def test_reformat_frame_передаёт_threads_1_и_fast_bilinear() -> None:
    seen: list[dict[str, Any]] = []

    class _ModernFrame:
        def reformat(self, **kw: Any) -> str:
            seen.append(kw)
            return "ok"

    class _LegacyFrame:
        def reformat(self, *, width: int, height: int, format: str) -> str:
            seen.append({"width": width, "height": height, "format": format})
            return "legacy"

    assert video_av.reformat_frame(_ModernFrame(), width=256, height=144, format="rgb24") == "ok"
    assert seen[-1] == {"width": 256, "height": 144, "format": "rgb24", "interpolation": "FAST_BILINEAR", "threads": 1}
    assert video_av.reformat_frame(_LegacyFrame(), width=256, height=144, format="rgb24") == "legacy"


def test_av_reader_детекция_в_потоке_камеры_не_будит_главный_цикл_в_покое(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakePlane:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.line_size = arr.shape[1]
            self.__array_interface__ = arr.__array_interface__

    class _FakeFrame:
        def __init__(self, arr: np.ndarray) -> None:
            self.width, self.height = arr.shape[1], arr.shape[0]
            self.planes = [_FakePlane(arr)]
            self.reformats = 0

        def reformat(self, **kw: Any) -> Any:
            self.reformats += 1
            return types.SimpleNamespace(to_ndarray=lambda: np.zeros((kw["height"], kw["width"], 3), dtype=np.uint8))

    class _FakePkt:
        def __init__(self, idx: int) -> None:
            self.idx, self.dts, self.is_keyframe, self.size = idx, idx, True, 10_000

    calm = np.full((180, 320), 130, dtype=np.uint8)
    calm[:16, :] = 20
    calm[-16:, :] = 240
    calm2 = calm.copy()
    calm2[80:96, 80:96] = 133
    moved1 = calm.copy()
    moved1[40:120, 80:180] = 230
    moved2 = calm.copy()
    moved2[40:120, 110:210] = 230
    moved3 = calm.copy()
    moved3[40:120, 140:240] = 230
    # 25 спокойных кадров (калибровка + покой), затем 3 кадра со смещающимся объектом.
    frames_seq = [calm if i % 2 == 0 else calm2 for i in range(25)] + [moved1, moved2, moved3]
    fake_time = [0.0]

    class _FakeCC:
        thread_count = 0
        options: dict[str, str] = {}
        skip_frame = ""

        def decode(self, pkt: _FakePkt) -> list[_FakeFrame]:
            return [_FakeFrame(frames_seq[pkt.idx])]

    class _FakeContainer:
        def __init__(self) -> None:
            self.cc = _FakeCC()
            self.streams = types.SimpleNamespace(video=[types.SimpleNamespace(codec_context=self.cc)])

        def demux(self, _st: Any = None) -> Any:
            for idx in range(len(frames_seq)):
                fake_time[0] = idx * 0.1
                yield _FakePkt(idx)

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=lambda *_a, **_kw: _FakeContainer()))
    monkeypatch.setattr(video_av.time, "monotonic", lambda: fake_time[0])

    async def _run() -> None:
        det = motion.Detector(np, need_boxes=True)
        delivered: list[tuple[float | None, list[Any], Any]] = []
        spec = ReaderSpec(
            key="sub", stream="cam1_sub", record_dir=None, detect_fps=5.0,
            person_width=640, person_ratio=1, preview_dir=None, latest=False, keyframes_only=True,
        )
        reader = video_av.AvReader(
            spec, recorder_preview.PreviewTune(), video_av.tune_of(None),
            load_key="cam:1:sub", loop=asyncio.get_running_loop(), np=np,
            on_motion_frame=None, on_latest=None, on_progress=lambda: None,
            detector=det, on_motion_result=lambda s, bx, b: delivered.append((s, bx, b)),
            has_active_state=lambda: False,
        )
        reader.start()
        await asyncio.wait_for(reader.done.wait(), timeout=5.0)
        reader.join(2.0)
        # 25 спокойных кадров НЕ будили главный цикл; доставлены только кадры с реальным движением и ленивым AvFrameRef.
        assert 1 <= len(delivered) <= 3
        assert all(s and s > 0.0 for s, _, _ in delivered)
        assert all(isinstance(b, video_av.AvFrameRef) and b.frame.reformats == 0 for _, _, b in delivered)

    asyncio.run(_run())


def test_adaptive_gate_затяжное_движение_на_коротком_gop_уходит_в_ключевые_и_будится_на_rising() -> None:
    tune = video_av.tune_of({
        "adaptive": {
            "warmupSec": 1.0,
            "idleAfterSec": 6.0,
            "activeBurstSec": 3.0,
            "probeHoldSec": 1.5,
            "sustainedKeyMaxGopSec": 2.5,
        },
    })
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    assert gate.on_packet(True, 10_000, 0.0) == "decode"
    assert gate.on_packet(True, 10_000, 1.2) == "decode_key"
    assert gate.active is False

    # Начало движения: стартовый разгон 3.0 с на полном декоде.
    assert gate.on_packet(False, 200, 2.0, motion_active=True) == "wake_gop"
    assert gate.on_packet(False, 200, 4.5, motion_active=True) == "decode"
    # После 3.0 с разгона при продолжающемся движении — переход на ключевые кадры (экономия 4–5× CPU).
    assert gate.on_packet(False, 200, 5.1, motion_active=True) == "skip"
    assert gate.active is False
    assert gate.on_packet(True, 10_000, 6.0, motion_active=True) == "decode_key"
    # Всплески P-пакетов в режиме затяжного движения не будят полный декод.
    assert gate.on_packet(False, 5_000, 6.1, motion_active=True) == "skip"
    assert gate.on_packet(False, 5_000, 6.2, motion_active=True) == "skip"
    assert gate.active is False
    # Кандидат объекта (`rising=True`) будит немедленно для быстрого подтверждения, затем снова сон.
    assert gate.on_packet(False, 200, 7.0, motion_active=True, rising=True) == "wake_gop"
    assert gate.active is True
    assert gate.on_packet(False, 200, 8.6, motion_active=True, rising=False) == "skip"
    assert gate.active is False
    # После паузы >= idleAfterSec новое движение снова получает свежий 3-секундный разгон.
    assert gate.on_packet(False, 200, 16.0, motion_active=True) == "wake_gop"
    assert gate.active is True

    # При `allow_sustained_key=False` (локальные лица/номера) затяжное движение остаётся на полном декоде.
    local_gate = video_av.AdaptiveGate(tune, start_at=0.0, allow_sustained_key=False)
    local_gate.on_packet(True, 10_000, 0.0)
    local_gate.on_packet(True, 10_000, 1.2)
    assert local_gate.on_packet(False, 200, 2.0, motion_active=True) == "wake_gop"
    assert local_gate.on_packet(False, 200, 6.0, motion_active=True) == "decode"


def test_adaptive_gate_одиночный_шумный_кадр_держит_только_probe_hold() -> None:
    tune = video_av.tune_of({"adaptive": {"warmupSec": 1.0, "idleAfterSec": 8.0, "probeHoldSec": 1.2}})
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    gate.on_packet(True, 10_000, 0.0)
    gate.on_packet(True, 10_000, 1.2)
    assert gate.active is False
    # Одиночный неподтверждённый кадр движения (`motion_probe=True`) будит только на 1.2 с, а не на 8 с.
    assert gate.on_packet(False, 200, 2.0, motion_probe=True) == "wake_gop"
    assert gate.on_packet(False, 200, 2.5, motion_probe=False) == "decode"
    assert gate.on_packet(False, 200, 3.3, motion_probe=False) == "skip"
    assert gate.active is False


def test_живая_камера_идёт_в_своей_очереди_берёт_свежий_кадр_после_семафора_и_отдаёт_возраст(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock
    from mega_home.core.video_pipeline import CameraPipeline

    async def _run() -> None:
        bg_sem = asyncio.Semaphore(1)
        live_sem = asyncio.Semaphore(1)
        # Имитируем занятую фоновую очередь других камер.
        await bg_sem.acquire()
        seen_frames: list[Any] = []

        def fake_detect(_np: Any, _model: Any, frame: Any, *_a: Any, **_kw: Any) -> Any:
            seen_frames.append(frame)
            return {"person": (0.9, (10.0, 10.0, 80.0, 90.0))}, None, [(10.0, 10.0, 80.0, 90.0)], 0.001

        monkeypatch.setattr(motion, "_detect_objects", fake_detect)
        monkeypatch.setattr(motion, "_person_shot", lambda frame, *_a: seen_frames.append(("shot", frame)) or b"jpg")
        base_now = video_av.time.monotonic()
        fresh = video_av.AvFrameRef(object(), 640, 360, captured_at=base_now - 0.25)
        stale = video_av.AvFrameRef(object(), 640, 360, captured_at=base_now - 1.25)

        params = {"fps": 5, "frames": 1, "person": {"every": 0.5, "classes": {"person": [0]}}}
        plan = types.SimpleNamespace(id="live1", streams={}, detect=types.SimpleNamespace(params=params), record=None)
        rec = types.SimpleNamespace(publish=Mock(), detect_sem=bg_sem, live_detect_sem=live_sem)
        pipe = CameraPipeline(rec, plan, tmp_path)
        pipe.touch_live_watch()
        watch = person.PersonWatch(every=0.5, threshold=0.5, frames=1, hold=30.0)
        run = motion.MotionLoop(
            np, params, emit=pipe.emit, on_person_boxes=pipe.person_boxes,
            live_watch=lambda: True, detect_sem=bg_sem, live_detect_sem=live_sem,
            fresh_frame=lambda: fresh, person=(watch, object(), motion.PersonTune()),
        )
        pipe._loops["sub"] = run
        # Живая камера не блокируется занятым bg_sem: при движении использует согласованную пару (кадр, motion_boxes),
        # а при живом просмотре без motion_boxes берёт свежий кадр (fresh) уже после ожидания семафора.
        await asyncio.wait_for(run.step_detected(0.1, [(10, 10, 80, 90)], stale), timeout=1.0)
        assert seen_frames == [stale, ("shot", stale)]
        seen_frames.clear()
        run._last_detect = -1e9
        await asyncio.wait_for(run.step_detected(0.0, [], stale), timeout=1.0)
        assert seen_frames == [fresh]
        # Очередь `_av_frames` проигрывает счётчики движения по промежуточным кадрам, а нейросеть пускает на самом свежем.
        q: asyncio.Queue[tuple[float | None, list[Any], Any | None]] = asyncio.Queue()
        got: list[tuple[Any, ...]] = []

        class _FakeRun:
            def note_motion(self, s: float | None, bx: list[Any] | None = None) -> None:
                got.append(("note", s, bx))

            async def step_detected(self, s: float | None, bx: list[Any], b: Any | None) -> None:
                got.append(("step", s, bx, b))

        q.put_nowait((0.05, [(1, 1, 2, 2)], stale))
        q.put_nowait((0.0, [], fresh))
        task = asyncio.create_task(pipe._av_frames(q, _FakeRun(), "sub"))  # type: ignore[arg-type]
        await asyncio.sleep(0.02)
        task.cancel()
        assert got == [("note", 0.05, [(1, 1, 2, 2)]), ("step", 0.0, [], fresh)]
        # В ответе `live_detect` отдаётся возраст кадра `personAgeMs` (~250 мс от fresh).
        det = pipe.live_detect(watch=False)
        assert 200 <= det["personAgeMs"] <= 600

    asyncio.run(_run())


def test_av_reader_останавливается_на_потоке_только_со_звуком_и_av_runner_не_плодит_дубликаты(monkeypatch: pytest.MonkeyPatch) -> None:
    open_opts: list[dict[str, Any]] = []

    class _AudioOnlyPkt:
        dts = 1
        stream_index = 1
        is_keyframe = False
        size = 160

    class _FakeCC:
        thread_count = 0
        options: dict[str, str] = {}
        skip_frame = ""

        def decode(self, _pkt: Any) -> list[Any]:
            raise AssertionError("аудио-пакеты не должны попадать в видеодекодер")

    class _FakeContainer:
        def __init__(self) -> None:
            self.streams = types.SimpleNamespace(video=[types.SimpleNamespace(index=0, codec_context=_FakeCC())])

        def demux(self) -> Any:
            while True:
                yield _AudioOnlyPkt()

        def close(self) -> None:
            pass

    def fake_open(_url: str, *, options: dict[str, Any], **_kw: Any) -> _FakeContainer:
        open_opts.append(dict(options))
        return _FakeContainer()

    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=fake_open))

    async def _run() -> None:
        spec = ReaderSpec(
            key="sub", stream="cam_audio_only", record_dir=None, detect_fps=5.0,
            person_width=None, person_ratio=1, preview_dir=None, latest=False, keyframes_only=False,
        )
        reader = video_av.AvReader(
            spec, recorder_preview.PreviewTune(), video_av.tune_of(None),
            load_key="cam:a:sub", loop=asyncio.get_running_loop(), np=np,
            on_motion_frame=lambda _g, _b: None, on_latest=None, on_progress=lambda: None,
        )
        reader.start()
        await asyncio.sleep(0.05)
        assert open_opts and open_opts[0].get("allowed_media_types") == "video"
        reader.stop()
        await asyncio.wait_for(reader.done.wait(), timeout=2.0)
        reader.join(2.0)
        assert not reader.is_alive()

        # AvRunner не должен запускать второй поток, пока предыдущий ещё жив (`is_alive() == True`).
        spawns = [0]
        alive = [True]

        class _StuckReader:
            def __init__(self) -> None:
                self.done = asyncio.Event()
                self.error = ""

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def is_alive(self) -> bool:
                return alive[0]

            def join(self, _timeout: float = 5.0) -> None:
                pass

        async def spawn() -> Any:
            spawns[0] += 1
            return _StuckReader()

        runner = video_av.AvRunner("cam:stuck:sub", stall_s=0.05, restart_s=0.02, scan_s=0.02)
        task = asyncio.create_task(runner.run(spawn, lambda: asyncio.sleep(0, result=0.0)))
        await asyncio.sleep(0.25)
        assert spawns[0] == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())


def test_adaptive_gate_wake_probe_будит_сон_на_probe_hold_s() -> None:
    tune = video_av.tune_of({"adaptive": {"warmupSec": 2.0, "idleAfterSec": 2.0, "probeHoldSec": 1.5}})
    gate = video_av.AdaptiveGate(tune, start_at=0.0)
    gate.on_packet(True, 5000, 0.0)
    gate.on_packet(True, 5000, 2.0)
    assert gate.on_packet(True, 5000, 5.0) == "decode_key"
    assert gate.active is False

    # Первое заметное изменение на ключевом кадре будит полный декод на probeHoldSec (1.5 с).
    gate.wake_probe(5.0)
    assert gate.active is True
    assert gate.on_packet(False, 500, 5.5) == "decode"
    # Если движение не подтвердилось за 1.5 с — засыпает обратно.
    assert gate.on_packet(False, 500, 6.6) == "skip"
    assert gate.active is False


def test_idle_key_changed_отсекает_рассыпанный_шум_маску_калибровку_и_вспышку_но_будит_на_объекте() -> None:
    from types import SimpleNamespace

    prev = np.full((video_av.HEIGHT, video_av.WIDTH), 80, dtype=np.uint8)
    det = SimpleNamespace(threshold=30.0, area=6, lightning=0.8, masked=None, calibrating=False)

    # 1) 40 разбросанных по кадру одиночных пикселей ИК-шума — НЕ будят (в каждом окне 16x16 < 6 пикселей).
    noisy = prev.copy()
    for i in range(40):
        noisy[(i * 7) % video_av.HEIGHT, (i * 19) % video_av.WIDTH] = 200
    assert video_av._idle_key_changed(np, prev, noisy, det, min_cells=2) is False  # noqa: SLF001

    # 2) Компактный объект 16x24 (затрагивает ≥ 2 окна 16x16) — БУДИТ.
    obj = prev.copy()
    obj[32:56, 64:80] = 200
    assert video_av._idle_key_changed(np, prev, obj, det, min_cells=2) is True  # noqa: SLF001

    # 3) Тот же объект в закрытой маской зоне — НЕ будит.
    mask = np.zeros((video_av.HEIGHT, video_av.WIDTH), dtype=bool)
    mask[20:70, 50:100] = True
    det.masked = mask
    assert video_av._idle_key_changed(np, prev, obj, det, min_cells=2) is False  # noqa: SLF001
    det.masked = None

    # 4) Вспышка > lightning (переключение ИК день/ночь) и калибровка — НЕ будят.
    flash = np.full_like(prev, 220)
    assert video_av._idle_key_changed(np, prev, flash, det, min_cells=2) is False  # noqa: SLF001
    det.calibrating = True
    assert video_av._idle_key_changed(np, prev, obj, det, min_cells=2) is False  # noqa: SLF001


def test_display_aspect_of_учитывает_sar_анаморфный_d1_и_квадратные_4_3() -> None:
    from fractions import Fraction

    assert video_av.display_aspect_of(2560, 1920) == pytest.approx(4.0 / 3.0)
    assert video_av.display_aspect_of(640, 480) == pytest.approx(4.0 / 3.0)
    assert video_av.display_aspect_of(1920, 1080) == pytest.approx(16.0 / 9.0)
    # Стандартный анаморфный D1/PAL без SAR откатывается на 16:9.
    assert video_av.display_aspect_of(704, 576) == pytest.approx(16.0 / 9.0)
    assert video_av.display_aspect_of(720, 480) == pytest.approx(16.0 / 9.0)
    # Явный SAR перекрывает эвристику D1.
    assert video_av.display_aspect_of(704, 576, Fraction(12, 11)) == pytest.approx(4.0 / 3.0)
    assert video_av.display_aspect_of(704, 576, (16, 11)) == pytest.approx(16.0 / 9.0)
