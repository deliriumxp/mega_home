"""Ограничение потоков BLAS для нейросетей (`core/nn.py`): суффиксы 64/32 и отсутствие скрытой нагрузки."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mega_home.core import nn


def _reset_blas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nn, "_blas_limited", False)
    monkeypatch.setattr(nn, "_blas_calls", 0)


def test_limit_blas_threads_проходит_все_библиотеки_и_суффиксы_64(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_blas(monkeypatch)
    maps = "\n".join([
        "7f00-7f01 r-xp 0000 00:00 1 /usr/lib/libopenblas.so.0",
        "7f02-7f03 r-xp 0000 00:00 2 /opt/numpy.libs/libscipy_openblas64_-deadbeef.so",
        "7f04-7f05 r-xp 0000 00:00 3 /usr/lib/libc.so.6",
    ])
    orig_read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: maps if str(self) == "/proc/self/maps" else orig_read_text(self, *a, **kw),
    )

    calls: list[tuple[str | None, str, int]] = []

    def make_fn(path: str | None, name: str):
        def _fn(n: int) -> None:
            calls.append((path, name, n))

        return _fn

    fake_libs: dict[str | None, Any] = {
        None: SimpleNamespace(),
        "/usr/lib/libopenblas.so.0": SimpleNamespace(openblas_set_num_threads=make_fn("/usr/lib/libopenblas.so.0", "openblas_set_num_threads")),
        "/opt/numpy.libs/libscipy_openblas64_-deadbeef.so": SimpleNamespace(
            scipy_openblas_set_num_threads64_=make_fn("/opt/numpy.libs/libscipy_openblas64_-deadbeef.so", "scipy_openblas_set_num_threads64_"),
        ),
    }
    monkeypatch.setattr(ctypes, "CDLL", lambda path: fake_libs[path])

    assert nn.limit_blas_threads() == 2
    assert calls == [
        ("/usr/lib/libopenblas.so.0", "openblas_set_num_threads", 1),
        ("/opt/numpy.libs/libscipy_openblas64_-deadbeef.so", "scipy_openblas_set_num_threads64_", 1),
    ]
    # Повторный вызов не ходит в /proc и возвращает кэшированный результат.
    assert nn.limit_blas_threads() == 2
    assert len(calls) == 2


def test_limit_blas_threads_повторяет_после_загрузки_numpy_и_пишет_в_лог_при_неизвестном_символе(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _reset_blas(monkeypatch)
    maps_value = ["7f04-7f05 r-xp 0000 00:00 3 /usr/lib/libc.so.6"]
    orig_read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: maps_value[0] if str(self) == "/proc/self/maps" else orig_read_text(self, *a, **kw),
    )
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: SimpleNamespace())

    # До загрузки BLAS кэш не фиксируется.
    assert nn.limit_blas_threads() == 0
    assert nn._blas_limited is False  # noqa: SLF001

    # Библиотека BLAS появилась, но известный символ не найден — пишем предупреждение один раз.
    maps_value[0] = "7f02-7f03 r-xp 0000 00:00 2 /opt/libmystery_openblas.so"
    with caplog.at_level(logging.WARNING, logger=nn.LOGGER.name):
        assert nn.limit_blas_threads() == 0
    assert nn._blas_limited is True  # noqa: SLF001
    assert any("Не удалось ограничить потоки BLAS" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("mode", ["pre_imported_numpy", "via_import_numpy"])
def test_нейросети_не_жгут_скрытое_время_фоновых_потоков_blas(mode: str) -> None:
    """Замок против утечки нагрузки нейросетей в строку HA: время процесса должно совпадать со временем потока."""
    core_parent = Path(__file__).resolve().parents[1] / "custom_components" / "mega_home"
    script = f"""
import json, sys, time
sys.path.insert(0, {str(core_parent)!r})
if {mode!r} == "pre_imported_numpy":
    import numpy as np
    from core import nn, person, face
    limited = nn.limit_blas_threads()
else:
    from core import nn, person, face
    np = nn.import_numpy()
    limited = nn.limit_blas_threads()

model = person.load(np, variant="fast")
det = nn.load_graph(np, face.DET_MODEL)
img_p = np.zeros((3, 160, 256), dtype=np.float32)
img_f = np.zeros((3, 160, 256), dtype=np.float32)
nn.run_graph(np, model["graph"], img_p)

t0, p0 = time.thread_time(), time.process_time()
for _ in range(3):
    nn.run_graph(np, model["graph"], img_p)
    nn.run_graph(np, det, img_f)
dt, dp = time.thread_time() - t0, time.process_time() - p0
print(json.dumps({{"limited": limited, "thread": dt, "proc": dp}}))
"""
    env = {k: v for k, v in os.environ.items() if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS")}
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert data["limited"] >= 1
    assert data["thread"] > 0
    assert data["proc"] / data["thread"] <= 1.25, f"Скрытая нагрузка фоновых потоков BLAS: {data}"


def test_одновременный_старт_камер_читает_веса_однократно(monkeypatch, tmp_path: Path) -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    calls = []

    def read(_np, path):
        calls.append(path)
        time.sleep(0.02)
        return {"ops": []}

    monkeypatch.setattr(nn, "_cache", {})
    monkeypatch.setattr(nn, "_read_graph", read)
    path = tmp_path / "test.npz"
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: nn.load_graph(None, path), range(6)))
    assert calls == [path]
    assert all(result is results[0] for result in results)


def test_свёртки_и_максимум_совпадают_с_прежним_порядком_float32() -> None:
    np = nn.import_numpy()
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10, 9, 12)).astype(np.float32)
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, ::2, ::2]
    op = {"op": "conv", "in": [0], "out": 1, "s": 2, "p": [1] * 4}

    def run(**params):
        return nn.run_graph(np, {"ops": [{**op, **params}], "outputs": [1]}, x)[0]

    dw = rng.normal(size=(10, 3, 3)).astype(np.float32)
    expected = windows[:, :, :, 0, 0] * dw[:, 0, 0, None, None]
    for i in range(1, 9):
        y, z = divmod(i, 3)
        expected += windows[:, :, :, y, z] * dw[:, y, z, None, None]
    dw_cols = windows.transpose(0, 3, 4, 1, 2).copy().reshape(10, 9, -1)
    dw_mat = np.ascontiguousarray(dw.reshape(10, 1, 9))
    got_dw = run(dw=dw_mat, dk=(3, 3))
    assert got_dw.tobytes() == (dw_mat @ dw_cols).reshape(expected.shape).tobytes()
    assert np.allclose(got_dw, expected, atol=1e-5)
    assert run(dw=dw).tobytes() == got_dw.tobytes()
    # Последний блок неполный, пять групп по два канала.
    gw = rng.normal(size=(5, 3, 18)).astype(np.float32)
    cols = windows.transpose(0, 3, 4, 1, 2).copy().reshape(5, 18, -1)
    assert run(gw=gw, gk=(5, 2, 3, 3)).tobytes() == (gw @ cols).tobytes()
    for k in (5, 9, 13):
        pad = (k // 2, k // 2)
        src = np.pad(x, ((0, 0), pad, pad), constant_values=-1e30)
        expected = np.lib.stride_tricks.sliding_window_view(src, (k, k), axis=(1, 2)).max(axis=(-2, -1))
        assert run(op="maxpool", k=k, s=1, p=[k // 2] * 4).tobytes() == expected.tobytes()
