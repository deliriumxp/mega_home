"""Тесты распознавания ладони и 21 ключевой точки кисти (`video_engine/hand.py`, `hand_watch.py`)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from video_engine import hand, hand_watch, nn


def test_hand_models_available_and_load_native() -> None:
    assert hand.available()
    np_mod = nn.import_numpy()
    models = hand.load(np_mod)
    assert "_native" in models["palm"]
    assert "_native" in models["hand"]
    assert models["anchors"].shape == (2016, 2)


def test_anchors_layout_matches_mediapipe() -> None:
    np_mod = nn.import_numpy()
    anc = hand._anchors(np_mod)  # noqa: SLF001
    assert anc.shape == (2016, 2)
    assert np.allclose(anc[0], [0.5 / 24.0, 0.5 / 24.0], atol=1e-6)
    assert np.allclose(anc[1], [0.5 / 24.0, 0.5 / 24.0], atol=1e-6)
    assert np.allclose(anc[1152], [0.5 / 12.0, 0.5 / 12.0], atol=1e-6)
    assert np.allclose(anc[-1], [11.5 / 12.0, 11.5 / 12.0], atol=1e-6)


def test_detect_hands_empty_frame_returns_no_false_positives() -> None:
    np_mod = nn.import_numpy()
    models = hand.load(np_mod)
    blank = Image.new("RGB", (640, 360), (24, 28, 32))
    items = hand.detect_hands(np_mod, models, blank)
    assert items == []


def test_detect_hands_and_tracker_on_real_sample() -> None:
    sample = Path("/tmp/hand_probe/real_0.jpg")
    if not sample.is_file():
        pytest.skip("нет тестового кадра /tmp/hand_probe/real_0.jpg")
    np_mod = nn.import_numpy()
    models = hand.load(np_mod)
    raw = sample.read_bytes()
    tracker = hand.HandTracker(detect_every=8)
    first = tracker.detect(np_mod, models, raw, max_hands=2)
    assert len(first) == 2
    for item in first:
        assert len(item["box"]) == 4
        assert len(item["kpts"]) == 21
        assert item["handedness"] in ("L", "R")
        assert 0.5 <= item["score"] <= 1.0
        assert all(len(p) == 3 for p in item["kpts"])
    # Второй кадр должен отработать через трекер ROI без полного поиска ладони.
    second = tracker.detect(np_mod, models, raw, max_hands=2)
    assert len(second) == 2
    for a, b in zip(first, second):
        dist = abs(a["kpts"][0][0] - b["kpts"][0][0]) + abs(a["kpts"][0][1] - b["kpts"][0][1])
        assert dist < 0.08


def test_hand_watch_runs_only_while_watched_and_notifies_live(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        changes: list[int] = []
        fake_item = {
            "box": [0.2, 0.2, 0.2, 0.3],
            "score": 0.92,
            "handedness": "R",
            "kpts": [[0.3, 0.35, 0.0] for _ in range(21)],
        }

        def fake_infer(*_args: Any, **_kwargs: Any) -> tuple[list[dict[str, Any]], float]:
            return [fake_item], 0.01

        monkeypatch.setattr(hand_watch, "_infer", fake_infer)
        monkeypatch.setattr(hand, "available", lambda: True)

        class _Env:
            async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

        rec = SimpleNamespace(env=_Env(), inference_budget=None, rate_scale=lambda *_a, **_k: 1.0)
        plan = SimpleNamespace(id="cam-1", detect=SimpleNamespace(params={"hand": {"stepSec": 0.08, "ttlSec": 1.5}}))
        stamp = [time.time()]
        pipe = SimpleNamespace(
            rec=rec,
            plan=plan,
            fresh_frame=lambda: (Image.new("RGB", (160, 90)), stamp[0], time.monotonic()),
            latest=lambda: None,
            hi_res_jpeg=lambda **_k: asyncio.sleep(0, result=None),
            recent_person_boxes=lambda _age=0.5: None,
            note_live_change=lambda: changes.append(1),
        )
        watch = hand_watch.HandWatch(pipe)  # type: ignore[arg-type]
        assert watch.available is True
        assert watch.task is None
        assert watch.live_items() == []

        watch.watch(time.monotonic() + 0.4)
        assert watch.task is not None
        for _ in range(20):
            if watch.live_items():
                break
            await asyncio.sleep(0.03)
        items = watch.live_items()
        assert len(items) == 1
        assert items[0]["handedness"] == "R"
        assert len(changes) >= 1

        watch.close()
        assert watch.live_items() == []

    asyncio.run(_run())
