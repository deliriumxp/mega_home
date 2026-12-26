"""Точечные тесты волны 5 оптимизаций и исправлений видеодвижка."""

from __future__ import annotations

import asyncio
import io
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from video_engine import (
    cpu_governor,
    hand,
    hand_watch,
    native_nn,
    nn,
    plate,
    recorder_index,
    recorder_sink,
)


def test_palm_и_hand_добавлены_в_model_hw_bounds_и_крошечный_вход_не_падает() -> None:
    assert native_nn._MODEL_HW_BOUNDS["palm_det.npz"] == ((192, 192), (192, 192))  # noqa: SLF001
    assert native_nn._MODEL_HW_BOUNDS["hand_pose.npz"] == ((224, 224), (224, 224))  # noqa: SLF001
    eng = native_nn.get_engine()
    if eng is None:
        pytest.skip("нет нативного движка")
    models = hand.load(np)
    for name, key in (("palm_det.npz", "palm"), ("hand_pose.npz", "hand")):
        plan = models[key]["_native"]
        assert plan["min_hw"] == native_nn._MODEL_HW_BOUNDS[name][0]  # noqa: SLF001
        assert plan["has_dropped_w"] is True
    tiny = np.zeros((3, 128, 128), dtype=np.float32)
    palm_outs = nn.run_graph(np, models["palm"], tiny)
    assert len(palm_outs) == 4
    # hand_pose имеет фиксированную голову 2×2 после 6 шагов s=2: проверяем срабатывание fallback без SIGSEGV.
    try:
        hand_outs = nn.run_graph(np, models["hand"], tiny)
        assert len(hand_outs) == 3
    except RuntimeError as err:
        assert "ошибка нативного исполнителя графа" in str(err)


def test_hand_letterbox_native_совпадает_с_pil() -> None:
    eng = native_nn.get_engine()
    if eng is None:
        pytest.skip("нет нативного движка")
    yy, xx = np.mgrid[0:360, 0:640]
    arr = np.stack([(xx * 255 // 639), (yy * 255 // 359), ((xx + yy) * 127 // 500) % 256], axis=-1).astype(np.uint8)
    pil = Image.fromarray(arr, mode="RGB")
    ratio = min(hand.PALM_INPUT / 640, hand.PALM_INPUT / 360)
    rw, rh = max(1, int(640 * ratio)), max(1, int(360 * ratio))
    pad_l, pad_t = (hand.PALM_INPUT - rw) // 2, (hand.PALM_INPUT - rh) // 2
    canvas = Image.new("RGB", (hand.PALM_INPUT, hand.PALM_INPUT), (0, 0, 0))
    canvas.paste(pil.resize((rw, rh), Image.Resampling.BILINEAR), (pad_l, pad_t))
    ref = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) * (1.0 / 255.0))
    got = eng.prepare_letterbox_rgb_norm(np, arr, hand.PALM_INPUT, hand.PALM_INPUT, rw, rh, pad_val=0.0)
    assert got.shape == ref.shape
    # Паддинг строго 0.0, внутри кадра совпадение с билинейным PIL.
    assert float(got[:, 0, 0].max()) == 0.0
    assert float(np.abs(got - ref).mean()) < 0.005


def test_hand_tracker_использует_reformat_crop_rgb_при_трекинге(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"full": 0, "crop": 0}
    full_img = np.zeros((540, 960, 3), dtype=np.uint8)

    class _FakeAvRef:
        width = 960
        height = 540

        def reformat_rgb(self, w: int, h: int) -> Any:
            calls["full"] += 1
            return np.zeros((h, w, 3), dtype=np.uint8)

        def reformat_crop_rgb(self, x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> tuple[Any, float, float, float, float]:
            calls["crop"] += 1
            return full_img[:h, :w].copy(), float(x0), float(y0), float(x1), float(y1)

    pts = np.array([[400.0 + i, 250.0 + i * 0.5] for i in range(21)], dtype=np.float32)
    fake_item = {
        "box": [0.4, 0.4, 0.1, 0.15],
        "score": 0.9,
        "handedness": "R",
        "kpts": [[0.45, 0.45, 0.0] for _ in range(21)],
    }
    monkeypatch.setattr(hand, "_infer_hand_roi", lambda *_a, **_kw: (fake_item, pts))
    monkeypatch.setattr(hand, "_detect_palms_on_pil", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("palm_det не должен вызываться")))

    tracker = hand.HandTracker(detect_every=8)
    tracker._rois = [(410.0, 260.0, 120.0, 0.2)]  # noqa: SLF001
    models = {"palm": {}, "hand": {}, "anchors": np.zeros((1, 2), dtype=np.float32)}
    items = tracker.detect(np, models, _FakeAvRef(), max_hands=1)
    assert len(items) == 1
    assert calls["crop"] == 1
    assert calls["full"] == 0


def test_hand_watch_делает_backoff_при_неудачном_hi_res_jpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        hi_calls = 0

        async def fail_hi(**_kw: Any) -> None:
            nonlocal hi_calls
            hi_calls += 1
            return None

        monkeypatch.setattr(hand, "available", lambda: True)

        class _Env:
            async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

        rec = SimpleNamespace(env=_Env(), inference_budget=None, rate_scale=lambda *_a, **_k: 1.0)
        plan = SimpleNamespace(id="cam-dead", detect=SimpleNamespace(params={"hand": {"stepSec": 0.08, "ttlSec": 1.0}}))
        pipe = SimpleNamespace(
            rec=rec,
            plan=plan,
            fresh_frame=lambda: None,
            latest=lambda: None,
            hi_res_jpeg=fail_hi,
            recent_person_boxes=lambda _age=0.5: None,
            note_live_change=lambda: None,
        )
        watch = hand_watch.HandWatch(pipe)  # type: ignore[arg-type]
        watch.watch(time.monotonic() + 0.35)
        await asyncio.sleep(0.32)
        assert hi_calls == 1
        assert watch._miss_streak == 1  # noqa: SLF001
        watch.stop_watch()
        assert watch._miss_streak == 0  # noqa: SLF001
        watch.close()

    asyncio.run(_run())


def test_plate_open_for_detect_один_open_и_hold_ocr_кропает_av(monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (2560, 1440), (30, 40, 50)).save(buf, format="JPEG", quality=70)
    raw = buf.getvalue()
    real_open = Image.open
    open_cnt = 0

    def counting_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal open_cnt
        open_cnt += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    det_img, fw, fh, shrunk = plate._open_for_detect(raw, 640, 384)  # noqa: SLF001
    assert open_cnt == 1
    assert (fw, fh) == (2560, 1440)
    assert shrunk is True
    assert det_img.width < 2560

    calls = {"full": 0, "crop": 0}
    seen_det_sizes: list[tuple[int, int]] = []

    class _FakeAv:
        width = 1920
        height = 1080

        def reformat_rgb(self, w: int, h: int) -> Any:
            calls["full"] += 1
            return np.zeros((h, w, 3), dtype=np.uint8)

        def reformat_crop_rgb(self, x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> tuple[Any, float, float, float, float]:
            calls["crop"] += 1
            return np.zeros((h, w, 3), dtype=np.uint8), float(x0), float(y0), float(x1), float(y1)

    monkeypatch.setattr(plate, "load_graph", lambda *_a: {})
    monkeypatch.setattr(plate, "_ocr_box", lambda *_a: ("А123ВС77", 0.9, 0.8, [], 1.0))
    res = plate.recognize_jpeg(np, _FakeAv(), {}, prev_plates=[("А123ВС77", [0.4, 0.5, 0.1, 0.05])])  # type: ignore[arg-type]
    assert len(res["plates"]) == 1
    assert calls["crop"] == 1 and calls["full"] == 0

    # При неподтверждённом prev_plates детектор получает уменьшенный кадр, не полный 1080p.
    monkeypatch.setattr(plate, "_ocr_box", lambda *_a: ("", 0.0, 0.0, [], 0.0))
    monkeypatch.setattr(plate, "detect_plates", lambda _np, _m, img, **_kw: seen_det_sizes.append(img.size) or [])
    plate.recognize_jpeg(np, Image.new("RGB", (1920, 1080), (0, 0, 0)), {}, prev_plates=[("А123ВС77", [0.4, 0.5, 0.1, 0.05])])  # type: ignore[arg-type]
    assert seen_det_sizes == [(640, 360)]


def test_cpu_governor_плавно_сбрасывает_давление_в_коридоре_62_70() -> None:
    now = [0.0]
    busy, total = [0], [0]
    seq = [0.0, 90.0, 90.0, 90.0] + [66.0] * 35
    idx = [0]

    def read_cpu() -> tuple[tuple[int, int], int]:
        pct = seq[idx[0]] if idx[0] < len(seq) else seq[-1]
        idx[0] += 1
        busy[0] += int(round(10 * pct))
        total[0] += 1000
        return (busy[0], total[0]), 4

    gov = cpu_governor.CpuGovernor(read_cpu=read_cpu, clock=lambda: now[0])
    gov.scale("bg")
    for _ in range(3):
        now[0] += 3.0
        gov.scale("bg")
    peak = gov.snapshot()["pressure"]
    assert peak > 0.5
    for _ in range(35):
        now[0] += 3.0
        gov.scale("bg")
    assert gov.snapshot()["pressure"] == 0.0
    assert gov.scale("bg") == 1.0


def test_recorder_index_fill_sizes_один_scandir_и_sink_без_повторного_stat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cam = tmp_path / "cam1"
    day = cam / "2026-12-26"
    prev = day / "preview"
    prev.mkdir(parents=True)
    seg = day / "120000-10000.mkv"
    seg.write_bytes(b"a" * 100)
    (day / "meta.json").write_bytes(b"{}")
    (prev / "p.mp4").write_bytes(b"b" * 50)

    idx = recorder_index.SegmentIndex(cam)
    idx.load(sizes=False)
    assert not idx.sizes_loaded

    real_scandir = os.scandir
    day_scans = 0

    def counting_scandir(path: Any = ".") -> Any:
        nonlocal day_scans
        if Path(path) == day:
            day_scans += 1
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", counting_scandir)
    assert idx.fill_sizes() is True
    assert day_scans == 1
    st = idx.stats()
    assert st["videoBytes"] == 100
    assert st["previewBytes"] == 50
    assert st["otherBytes"] == 2

    # RecordSink._save использует переданный размер из _scan_cache без повторного stat().
    src = tmp_path / "cache.mkv"
    src.write_bytes(b"x" * 77)
    spec = SimpleNamespace(id="cam1", pre_s=0.0, post_s=0.0, motion_mode=False)
    rec = SimpleNamespace(problem=lambda: "", storage=cam.parent)
    sink = recorder_sink.RecordSink(rec, spec, tmp_path / "cache_root")  # type: ignore[arg-type]
    sink.index = idx
    real_stat = Path.stat

    def forbid_src_stat(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == src:
            raise AssertionError("повторный stat() на куске не ожидался")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", forbid_src_stat)
    sink._save(src, 1_700_000_000.0, 10.0, None, 77)  # noqa: SLF001
    assert sink.saved == 1
    assert sink.saved_bytes == 77
