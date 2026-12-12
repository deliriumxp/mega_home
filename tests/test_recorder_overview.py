"""Обзор суток превью (`core/recorder_overview.py`): кадр раз в 15 минут одним файлом — превью крупных масштабов.

Здесь работает настоящий ffmpeg: куски превью — маленькие mp4, как у процесса превью, обзор собирается из них.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from mega_home.core import recorder_overview as ov
from mega_home.core.recorder_index import epoch_of
from mega_home.core.recorder_preview import PREVIEW_DIR, PreviewIndex, piece_name

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="нет ffmpeg")

DAY = "2026-10-20"


class _Env:
    async def run(self, func: Any, *args: Any) -> Any:
        return func(*args)


class _Index:
    def __init__(self) -> None:
        self.accounted = 0

    def account(self, _begin: float, size: int) -> None:
        self.accounted += size


class _Sink:
    def __init__(self, root: Path) -> None:
        self.spec = type("Spec", (), {"id": "cam"})()
        self.previews = PreviewIndex(root / "cam")
        self.index = _Index()


def _piece(root: Path, begin: float) -> None:
    folder = root / "cam" / DAY / PREVIEW_DIR
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=0.5:duration=600",
         "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", "-y", str(folder / piece_name(begin, 600.0))],
        check=True,
    )


def _pts(path: Path) -> list[float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return [float(line.strip(",")) for line in out.split()]


def test_обзор_суток_собирается_из_кусков_превью_по_сетке(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Кадр k сетки (начало суток UTC + k·15 мин) — из куска, который его накрывает; в файле кадр k — на
    секунде k − k₀, пустота без куска — без кадра. Проход сторожа берёт не больше `PASS_FRAMES` кадров."""
    start = epoch_of("20261020T000000")
    assert start is not None
    # 00:10–00:20 накрывает 00:15 (k=1), 00:30–00:40 — 00:30 (k=2), 01:00–01:10 — 01:00 (k=4); 00:45 (k=3) — пустота.
    for minutes in (10, 30, 60):
        _piece(tmp_path, start + minutes * 60)
    sink = _Sink(tmp_path)
    sink.previews.load()
    monkeypatch.setattr(ov, "PASS_FRAMES", 2)
    overviews = ov.Overviews(_Env())

    asyncio.run(overviews.step([sink]))
    built = tmp_path / "cam" / DAY / PREVIEW_DIR / ov.OVERVIEW_FILE
    assert _pts(built) == [0.0, 1.0]
    asyncio.run(overviews.step([sink]))
    assert _pts(built) == [0.0, 1.0, 3.0]
    assert sink.index.accounted > built.stat().st_size

    step = ov.STEP_S
    first_ms, stop_ms = int((start + step) * 1000), int((start + 5 * step) * 1000)
    assert overviews.listed(sink, start, start + 86400) == [[first_ms, stop_ms, step, False]]
    assert overviews.listed(sink, start + 86400, start + 2 * 86400) == []
    assert overviews.path(sink, first_ms / 1000) == built
    # Тот же обзор после перезапуска HA: кадры с диска, пересборки нет.
    again = ov.Overviews(_Env())
    mtime = built.stat().st_mtime_ns
    asyncio.run(again.step([sink]))
    assert built.stat().st_mtime_ns == mtime
    assert again.listed(sink, start, start + 86400) == [[first_ms, stop_ms, step, False]]


def test_несобравшиеся_сутки_повторяются_только_после_нового_кадра(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Отказ сборки — в журнале с хвостом stderr ffmpeg; сторож не пересобирает те же кадры каждую минуту
    (на obj68 сборка без результата шла весь день), а новый кадр — повод попробовать снова."""
    start = epoch_of("20261020T000000")
    assert start is not None
    for minutes in (10, 30):
        _piece(tmp_path, start + minutes * 60)
    sink = _Sink(tmp_path)
    sink.previews.load()
    monkeypatch.setattr(ov, "PASS_FRAMES", 1)
    overviews = ov.Overviews(_Env())
    builds: list[int] = []
    real = ov.Overviews._ffmpeg

    async def broken_build(self: ov.Overviews, nice: str, argv: list[str], key: str) -> str | None:
        if "concat" not in argv:
            return await real(self, nice, argv, key)
        builds.append(1)
        # Настоящий ffmpeg с заведомо неверным кодеком: причина — его собственный stderr.
        return await real(self, nice, [*argv[:-1], "-c:v", "no_such_codec", argv[-1]], key)

    monkeypatch.setattr(ov.Overviews, "_ffmpeg", broken_build)
    caplog.set_level("WARNING")
    asyncio.run(overviews.step([sink]))
    assert builds == [1]
    warning = next(r.getMessage() for r in caplog.records if "не собрался" in r.getMessage())
    assert "Encoder not found" in warning and "Повтор — после нового кадра" in warning
    # Кадров не прибавилось — сборки нет. PASS_FRAMES=1: второй кадр приходит только следующим проходом.
    monkeypatch.setattr(ov, "PASS_FRAMES", 0)
    asyncio.run(overviews.step([sink]))
    assert builds == [1]
    monkeypatch.setattr(ov, "PASS_FRAMES", 1)
    asyncio.run(overviews.step([sink]))
    assert builds == [1, 1]


def test_недописанный_кадр_с_диска_не_считается_готовым(tmp_path: Path) -> None:
    """Оборванный jpg после перезапуска HA удаляется и извлекается заново, а не ломает сборку суток."""
    folder = tmp_path / "cam" / DAY / PREVIEW_DIR / ov.OVERVIEW_DIR
    folder.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x36", "-frames:v", "1",
                    "-y", str(folder / "1.jpg")], check=True)
    whole = (folder / "1.jpg").read_bytes()
    (folder / "2.jpg").write_bytes(whole[: len(whole) // 2])
    (folder / "3.jpg").write_bytes(b"")
    state = ov._load(folder.parent)
    assert state.done == {1}
    assert sorted(p.name for p in folder.iterdir()) == ["1.jpg"]


def test_хвост_stderr_короткий_и_последний() -> None:
    err = "\n".join(f"строка {i}" for i in range(10)).encode() + b"\n\n"
    assert ov._tail(err) == "строка 7 | строка 8 | строка 9"
    long = ov._tail(("x" * 1000).encode())
    assert long.startswith("…") and len(long) == ov.TAIL_CHARS + 1


def test_обзор_подхватывает_готовый_на_старте_и_чистит_удалённый_день(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = epoch_of("20261020T000000")
    assert start is not None
    _piece(tmp_path, start + 600)
    folder = tmp_path / "cam" / DAY / PREVIEW_DIR
    jpg = folder / ov.OVERVIEW_DIR / "1.jpg"
    jpg.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x36", "-frames:v", "1", "-y", str(jpg)], check=True)
    built = folder / ov.OVERVIEW_FILE
    built.write_bytes(b"mp4")
    stamp = jpg.stat().st_mtime + 1
    os.utime(built, (stamp, stamp))
    sink = _Sink(tmp_path)
    sink.previews.load()
    monkeypatch.setattr(ov, "PASS_FRAMES", 0)
    overviews = ov.Overviews(_Env())
    asyncio.run(overviews.step([sink]))
    assert ("cam", DAY) in overviews._days and overviews.listed(sink, start, start + 86400)  # noqa: SLF001
    sink.previews.drop_day(DAY)
    asyncio.run(overviews.step([sink]))
    assert ("cam", DAY) not in overviews._days  # noqa: SLF001


def test_быстрая_проверка_whole_jpeg(tmp_path: Path) -> None:
    valid = tmp_path / "ok.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x36", "-frames:v", "1", "-y", str(valid)], check=True)
    raw = valid.read_bytes()
    bad_tail = tmp_path / "tail.jpg"
    bad_tail.write_bytes(raw[:-1])
    bad_head = tmp_path / "head.jpg"
    bad_head.write_bytes(b"xx" + raw[2:])
    assert ov._whole_jpeg(valid) is True  # noqa: SLF001
    assert ov._whole_jpeg(bad_tail) is False  # noqa: SLF001
    assert ov._whole_jpeg(bad_head) is False  # noqa: SLF001
    assert ov._whole_jpeg(tmp_path / "missing.jpg") is False  # noqa: SLF001


def test_инкрементальная_доклейка_сохраняет_pts_с_пропуском_и_откатывается(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = epoch_of("20261020T000000")
    assert start is not None
    # Стартовые куски покрывают k=1 (00:15) и k=2 (00:30).
    for minutes in (10, 30):
        _piece(tmp_path, start + minutes * 60)
    sink = _Sink(tmp_path)
    sink.previews.load()
    monkeypatch.setattr(ov, "PASS_FRAMES", 24)
    overviews = ov.Overviews(_Env())
    asyncio.run(overviews.step([sink]))
    built = tmp_path / "cam" / DAY / PREVIEW_DIR / ov.OVERVIEW_FILE
    assert _pts(built) == [0.0, 1.0]
    assert overviews._days[("cam", DAY)].built_frames == (1, 2)  # noqa: SLF001

    # Добавляем кусок с пропуском k=3 -> k=4 (01:00): должен доклеиться инкрементально через `-c copy`.
    _piece(tmp_path, start + 60 * 60)
    sink.previews.load()
    full_calls: list[list[int]] = []
    real_encode = ov.Overviews._encode_frames  # noqa: SLF001

    async def spy_encode(self: ov.Overviews, binary: str, nice: str, s: Any, folder: Path, frames: list[int], listing: Path, out: Path) -> str | None:
        full_calls.append(list(frames))
        return await real_encode(self, binary, nice, s, folder, frames, listing, out)

    monkeypatch.setattr(ov.Overviews, "_encode_frames", spy_encode)
    asyncio.run(overviews.step([sink]))
    assert full_calls == [[4]]
    assert _pts(built) == [0.0, 1.0, 3.0]

    # При сбое инкрементальной склейки (`_append_tail`) — откат на полную пересборку.
    _piece(tmp_path, start + 75 * 60)
    sink.previews.load()
    full_calls.clear()

    async def fail_append(*_args: Any) -> str:
        return "concat copy failed"

    monkeypatch.setattr(ov.Overviews, "_append_tail", fail_append)
    asyncio.run(overviews.step([sink]))
    assert full_calls == [[1, 2, 4, 5]]
    assert _pts(built) == [0.0, 1.0, 3.0, 4.0]
