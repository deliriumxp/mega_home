"""Превью-видео записи (`core/recorder_preview.py`, служба `/previews` и `/preview`).

⚠ ffmpeg здесь не запускается: куски — файлы с именами, как их кладёт процесс превью, список — CSV,
как его пишет `-segment_list`. Настоящая команда проверена на камере объекта 2026-10-24 (Tapo `.90.147`,
ffmpeg 7.1): куски по часам дома, список в секундах UTC, 320×180 — ~280 КБ на 10 минут.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from fake_host import FakeHost
import pytest

from mega_home.core import recorder as rec
from mega_home.core import services, storage, video_spec
from mega_home.core.recorder_api import start_api
from mega_home.core.recorder_preview import (
    MAX_CACHE_BYTES, PREVIEW_LIST, PreviewIndex, PreviewSink, PreviewTune, preview_output_args, tune_of, whole_fragments,
)
from mega_home.core.video_pipeline import CameraPipeline

CAMERA = {
    "id": "cam",
    "streams": {"main": {"name": "cam_main", "source": "rtsp://u:p@10.0.0.5/main"}},
    "record": {"stream": "main", "mode": "continuous"},
}


@pytest.fixture(autouse=True)
def _one_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "mounted", lambda: {"/": ("/dev/sda1", "ext4"), "/proc": ("proc", "proc")})


def _camera(root: Path) -> rec.RecordSink:
    recorder = rec.Recorder(FakeHost(root), lambda _listener: (lambda: None))
    recorder.storage = root
    # «Локальный диск» с лимитом: иначе хранилище во временной папке не годится (`problem`).
    recorder.local, recorder.limit = True, 1024**3
    section = video_spec.video_section({"video": {"storage": str(root), "local": True, "limitGb": 1, "cameras": [CAMERA]}})
    assert section is not None
    pipeline = CameraPipeline(recorder, section.cameras[0], root / ".cache")
    assert pipeline.record is not None
    pipeline.preview = pipeline.record.preview = PreviewSink(pipeline.record)
    recorder.pipelines = {"cam": pipeline}
    pipeline.record.preview.cache.mkdir(parents=True)
    pipeline.record.previews.loaded = True
    return pipeline.record


def _box(kind: bytes, body: bytes = b"") -> bytes:
    return (8 + len(body)).to_bytes(4, "big") + kind + body


def test_качество_превью_данными_конфига_в_пределах() -> None:
    """Высота, crf и ключевой кадр — раздел `preview` менеджера: подстройка без релиза дома."""
    assert tune_of(None) == PreviewTune(180, 33, 5)
    assert tune_of({"height": 241, "crf": 99, "gop": "x"}) == PreviewTune(240, 45, 5)
    argv = preview_output_args(tune_of({"height": 360, "crf": 28, "gop": 10}), Path("/c"))
    assert "movflags=+frag_keyframe+empty_moov+default_base_moof:flush_packets=1" in argv and "libx264" in argv
    assert argv[argv.index("-c:v") : argv.index("-c:v") + 4] == ["-c:v", "libx264", "-threads", "1"]
    assert argv[argv.index("-crf") + 1] == "28" and argv[argv.index("-g") + 1] == "10"
    assert argv[argv.index("-segment_list") + 1] == f"/c/{PREVIEW_LIST}" and argv[-1] == "/c/preview/%Y%m%dT%H%M%S.mp4"


def test_закрытые_куски_по_списку_ffmpeg_уходят_в_хранилище() -> None:
    """Список ffmpeg называет начало и конец в секундах UTC; первый кусок процесса — с нуля, его
    начало — в имени файла. Закрытый — в `<день>/preview/` с длительностью в имени, в индекс и в объём."""
    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    first, second = rec.epoch_of("20261024T100000"), rec.epoch_of("20261024T100937")
    assert first is not None and second is not None
    for stamp in ("20261024T100000", "20261024T100937", "20261024T102000"):
        (camera.preview.cache / f"{stamp}.mp4").write_bytes(b"m" * 10)
    listed = camera.cache / PREVIEW_LIST
    listed.write_text(f"20261024T100000.mp4,0.000000,{second - 2:.6f}\n")
    camera.preview.collect(False)
    day = root / "cam" / "2026-10-24" / "preview"
    assert sorted(p.name for p in day.iterdir()) == ["100000-575000.mp4"]
    # Дописанная строка — с прошлого места, неполная ждёт.
    with listed.open("a") as handle:
        handle.write(f"20261024T100937.mp4,{second:.6f},{second + 600:.6f}\n20261024T1020")
    camera.preview.collect(False)
    assert sorted(p.name for p in day.iterdir()) == ["100000-575000.mp4", "100937-600000.mp4"]
    assert [p[0] for p in camera.previews.between(first, first + 3600)] == [first, second]
    assert camera.index.size() == 0  # день кусков ещё не заведён — объём ляжет на день, когда он будет
    # Остановка: идущий кусок — до последней записи в файл.
    live = camera.preview.cache / "20261024T102000.mp4"
    stop = second + 900
    os.utime(live, (stop, stop))
    camera.preview.collect(True)
    assert "102000-277000.mp4" in {p.name for p in day.iterdir()} and not live.exists()


def test_новый_список_после_перезапуска_читается_с_начала() -> None:
    """Ревью 2026-10-27 (проверено пробой): смещение в списке превью не сбрасывалось, и после первого перезапуска
    читателя новый, более короткий список не читался — часы без превью и без обзора суток."""
    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    listed = camera.cache / PREVIEW_LIST
    first, second = rec.epoch_of("20261024T100000"), rec.epoch_of("20261024T101000")
    assert first is not None and second is not None
    (camera.preview.cache / "20261024T100000.mp4").write_bytes(b"m")
    listed.write_text(f"20261024T100000.mp4,{first:.6f},{first + 600:.6f}\n" + "x" * 200 + "\n")
    camera.preview.collect(False)
    # Новый ffmpeg начал список заново — он короче прежнего: читается с начала, даже без явного сброса.
    (camera.preview.cache / "20261024T101000.mp4").write_bytes(b"m")
    listed.write_text(f"20261024T101000.mp4,{second:.6f},{second + 600:.6f}\n")
    camera.preview.collect(False)
    assert [p[0] for p in camera.previews.between(first, first + 3600)] == [first, second]


def test_отказ_переноса_превью_не_роняет_разбор() -> None:
    """Отказ переноса куска превью (нет места, мигание NAS) вылетал из разбора и снимал декодер камеры с детекцией."""
    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    first = rec.epoch_of("20261024T100000")
    assert first is not None
    piece = camera.preview.cache / "20261024T100000.mp4"
    piece.write_bytes(b"m")
    (camera.cache / PREVIEW_LIST).write_text(f"20261024T100000.mp4,{first:.6f},{first + 600:.6f}\n")
    camera.rec.problem = lambda: ""  # type: ignore[method-assign]

    def broken(*_args: object) -> None:
        raise OSError(28, "No space left on device")

    camera.preview._store = broken  # type: ignore[method-assign]  # noqa: SLF001
    camera.preview.collect(False)
    assert piece.exists() and "No space left" in camera.preview.why


def test_список_без_часов_стены_длина_по_меткам_потока() -> None:
    """Выход превью у читателя конвейера идёт без `-use_wallclock_as_timestamps` (вход общий с копией
    записи): список называет метки потока, начало куска — в имени, длина — конец минус начало."""
    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    (camera.preview.cache / "20261024T100000.mp4").write_bytes(b"m" * 10)
    (camera.cache / PREVIEW_LIST).write_text("20261024T100000.mp4,12.500000,612.500000\n")
    camera.preview.collect(False)
    assert [p.name for p in (root / "cam" / "2026-10-24" / "preview").iterdir()] == ["100000-600000.mp4"]


def test_без_хранилища_кусок_не_ложится_на_флеш() -> None:
    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    camera.rec.problem = lambda: "диск хранилища не смонтирован"  # type: ignore[method-assign]
    piece = camera.preview.cache / "20261024T100000.mp4"
    piece.write_bytes(b"m")
    os.utime(piece, (time.time(), time.time()))
    camera.preview.collect(True)
    assert not (root / "cam").exists() and not piece.exists()


def test_идущий_кусок_отдаётся_до_целого_фрагмента() -> None:
    """ffmpeg дописывает хвост — телефон получает файл до конца последнего целого `moof` + `mdat`."""
    head = _box(b"ftyp", b"isom") + _box(b"moov", b"x" * 20)
    one = _box(b"moof", b"a" * 8) + _box(b"mdat", b"b" * 30)
    partial = _box(b"moof", b"c" * 8) + _box(b"mdat", b"d" * 30)[:20]
    assert whole_fragments(head + one + partial) == head + one
    assert whole_fragments(head) == b""
    # 64-битный размер (поле 1) и «до конца файла» (поле 0, недописан).
    big = (1).to_bytes(4, "big") + b"mdat" + (16 + 4).to_bytes(8, "big") + b"zzzz"
    assert whole_fragments(head + big) == head + big
    assert whole_fragments(head + one + (0).to_bytes(4, "big") + b"mdat" + b"q" * 9) == head + one


def test_служба_отдаёт_список_и_куски(tmp_path: Path) -> None:
    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    begin = rec.epoch_of("20261024T100000")
    assert begin is not None
    day = root / "cam" / "2026-10-24" / "preview"
    day.mkdir(parents=True)
    (day / "100000-600000.mp4").write_bytes(b"closed")
    camera.previews.loaded = False
    live = camera.preview.cache / "20261024T101000.mp4"
    head = _box(b"ftyp") + _box(b"moov")
    live.write_bytes(head + _box(b"moof") + _box(b"mdat", b"v") + _box(b"moof")[:5])
    os.utime(live, (begin + 700, begin + 700))
    recorder = camera.rec

    async def scenario() -> tuple:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                listing = await (await client.get(f"/previews?camera=cam&from={begin}&to={begin + 3600}")).json()
                closed = await client.get(f"/preview?camera=cam&start={int(begin * 1000)}")
                ranged = await client.get(f"/preview?camera=cam&start={int(begin * 1000)}", headers={"Range": "bytes=0-2"})
                going = await client.get(f"/preview?camera=cam&start={int((begin + 600) * 1000)}")
                missing = (await client.get(f"/preview?camera=cam&start={int((begin + 5) * 1000)}")).status
                assert (ranged.status, await ranged.read()) == (206, b"clo")
                return listing, (closed.status, closed.headers["Cache-Control"], await closed.read()), (
                    going.headers["Cache-Control"], await going.read()), missing
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    listing, closed, going, missing = asyncio.run(scenario())
    ms = int(begin * 1000)
    assert listing == {"previews": [[ms, ms + 600_000]], "live": [ms + 600_000, ms + 700_000], "overview": []}
    assert closed == (200, "private, max-age=31536000, immutable", b"closed")
    assert going == ("no-store", head + _box(b"moof") + _box(b"mdat", b"v"))
    assert missing == 404


def test_путь_превью_после_загрузки_совпадает_с_файлом(tmp_path: Path) -> None:
    """Как у кусков записи: `int(8.027 * 1000)` = 8026 — после перезапуска HA путь вёл мимо файла."""
    begin = rec.epoch_of("20261027T033037")
    assert begin is not None
    day = tmp_path / "cam" / "2026-10-27" / "preview"
    day.mkdir(parents=True)
    piece = day / "033037-8027.mp4"
    piece.write_bytes(b"x")
    index = PreviewIndex(tmp_path / "cam")
    index.load()
    assert index.path(begin) == piece


def test_служба_отдаёт_обзор_суток(tmp_path: Path) -> None:
    """Обзор суток (`recorder_overview.py`) — в списке `/previews` и файлом `/overview`: прошлые сутки — в кэше
    браузера, идущие растут каждые 10 минут — `no-store`."""
    from mega_home.core import recorder_overview as ov

    root = Path(tempfile.mkdtemp(prefix="pv-"))
    camera = _camera(root)
    recorder = camera.rec
    begin = rec.epoch_of("20261020T000000")
    assert begin is not None
    folder = root / "cam" / "2026-10-20" / "preview"
    folder.mkdir(parents=True)
    (folder / ov.OVERVIEW_FILE).write_bytes(b"overview")
    recorder.overviews._days[("cam", "2026-10-20")] = ov._Day(done={4, 9}, built=(4, 9))  # noqa: SLF001
    today = rec.day_of(time.time())
    (root / "cam" / today / "preview").mkdir(parents=True)
    (root / "cam" / today / "preview" / ov.OVERVIEW_FILE).write_bytes(b"today")
    recorder.overviews._days[("cam", today)] = ov._Day(done={0}, built=(0, 0))  # noqa: SLF001

    async def scenario() -> tuple:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                listing = await (await client.get(f"/previews?camera=cam&from={begin}&to={begin + 86400}")).json()
                first = int((begin + 4 * ov.STEP_S) * 1000)
                closed = await client.get(f"/overview?camera=cam&start={first}")
                ranged = await client.get(f"/overview?camera=cam&start={first}", headers={"Range": "bytes=0-2"})
                going = await client.get(f"/overview?camera=cam&start={int(time.time() * 1000)}")
                missing = (await client.get(f"/overview?camera=cam&start={int((begin - 86400) * 1000)}")).status
                assert (ranged.status, await ranged.read()) == (206, b"ove")
                return listing, (closed.status, closed.headers["Cache-Control"], await closed.read()), (
                    going.headers["Cache-Control"], await going.read()), missing
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    listing, closed, going, missing = asyncio.run(scenario())
    first, stop = int((begin + 4 * ov.STEP_S) * 1000), int((begin + 10 * ov.STEP_S) * 1000)
    assert listing["overview"] == [[first, stop, ov.STEP_S, False]]
    assert closed == (200, "private, max-age=31536000, immutable", b"overview")
    assert going == ("no-store", b"today")
    assert missing == 404


def test_индекс_превью_без_дублей_и_целыми_секундами(tmp_path: Path) -> None:
    begin = rec.epoch_of("20261027T033037")
    assert begin is not None
    index = PreviewIndex(tmp_path / "cam")
    index.add(begin + 0.4, 600.0)
    index.add(begin + 0.4, 595.0)
    pieces = index.between(begin, begin + 700)
    assert pieces == [(float(begin), 595.0)]
    path = index.path(begin)
    assert path is not None and path == index.path(begin + 0.4)


def test_ошибка_превью_сохраняет_смещение_списка_и_кэш_режется(tmp_path: Path) -> None:
    root = Path(tempfile.mkdtemp(prefix="pv-err-"))
    camera = _camera(root)
    assert camera.preview is not None
    first, second = rec.epoch_of("20261024T100000"), rec.epoch_of("20261024T101000")
    assert first is not None and second is not None
    (camera.preview.cache / "20261024T100000.mp4").write_bytes(b"a")
    (camera.preview.cache / "20261024T101000.mp4").write_bytes(b"b")
    listed = camera.cache / PREVIEW_LIST
    listed.write_text(
        f"20261024T100000.mp4,{first:.6f},{first + 600:.6f}\n"
        f"20261024T101000.mp4,{second:.6f},{second + 600:.6f}\n"
    )
    orig_store = camera.preview._store  # noqa: SLF001
    calls: list[str] = []

    def fail_second(path: Path, begin: float, length: float) -> None:
        calls.append(path.name)
        if "101000" in path.name and len(calls) == 2:
            raise OSError(28, "No space left")
        orig_store(path, begin, length)

    camera.preview._store = fail_second  # type: ignore[method-assign]  # noqa: SLF001
    camera.preview.collect(False)
    assert "No space left" in camera.preview.why
    assert (camera.preview.cache / "20261024T101000.mp4").exists()
    # Повторный разбор стартует ровно со второго куска, не перечитывая первый.
    camera.preview.collect(False)
    assert calls == ["20261024T100000.mp4", "20261024T101000.mp4", "20261024T101000.mp4"]
    assert not (camera.preview.cache / "20261024T101000.mp4").exists()

    # Сброс кэша при переполнении оставляет свежий (идущий) кусок нетронутым.
    for i in range(4):
        (camera.preview.cache / f"20261024T11{i:02d}00.mp4").write_bytes(b"x" * (12 * 1024 * 1024))
    camera.preview._shed_cache()  # noqa: SLF001
    left = sorted(p.name for p in camera.preview.cache.glob("*.mp4"))
    assert "20261024T110300.mp4" in left
    assert sum(p.stat().st_size for p in camera.preview.cache.glob("*.mp4")) <= MAX_CACHE_BYTES + 12 * 1024 * 1024


def test_служба_превью_без_preview_sink_и_при_пропавшем_live_кускe() -> None:
    root = Path(tempfile.mkdtemp(prefix="pv-edge-"))
    camera = _camera(root)
    begin = rec.epoch_of("20261024T100000")
    assert begin is not None
    camera.preview = None
    camera.rec.pipelines["cam"].preview = None

    async def scenario() -> tuple[dict, int]:
        runner = await start_api(camera.rec)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                listing = await (await client.get(f"/previews?camera=cam&from={begin}&to={begin + 3600}")).json()
                miss = (await client.get(f"/preview?camera=cam&start={int(begin * 1000)}")).status
                return listing, miss
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    listing, miss = asyncio.run(scenario())
    assert listing == {"previews": [], "live": None, "overview": []} and miss == 404
