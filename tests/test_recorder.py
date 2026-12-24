"""Запись камер (`core/recorder.py`, `core/recorder_api.py`): раздел конфига, хранилище, окна
движения, уборка, индекс и список воспроизведения.

⚠ ffmpeg и go2rtc здесь не запускаются: куски — пустые файлы с именами, как их кладёт
запись, длительность в имени. Настоящий поток проверен на стенде 2026-10-23 (камера
`192.168.88.202` → go2rtc 1.9.14 → куски Matroska → `ffmpeg:<список>#input=playlist`).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestClient, TestServer

from fake_host import FakeHost
import pytest

from mega_home.core import recorder as rec
from mega_home.core import recorder_damage, recorder_sink, services, storage, video_spec
from mega_home.core.recorder_api import start_api
from mega_home.core.recorder_index import SegmentIndex
from mega_home.core.video_pipeline import CameraPipeline


@pytest.fixture(autouse=True)
def _one_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Таблица монтирований — машина с одним диском: временная папка тестов бывает в tmpfs, а
    tmpfs для дома — ФС контейнера, под запись не годная (`storage.disk_kind`)."""
    monkeypatch.setattr(storage, "mounted", lambda: {"/": ("/dev/sda1", "ext4"), "/proc": ("proc", "proc")})


CAMERA_DEF = {
    "id": "onvif-aa",
    "streams": {"main": {"name": "onvif_aa_main", "source": "rtsp://u:p@10.0.0.5/live/main"}},
    "record": {
        "stream": "main",
        "mode": "motion",
        "retainDays": 3,
        "preSec": 10,
        "postSec": 20,
        "cameraMotion": {"access": "onvif-aa", "source": "events", "on": ['IsMotion" Value="true'], "off": ['IsMotion" Value="false']},
    },
}


def _camera(tmp_path: Path, **overrides) -> rec.RecordSink:
    cid = str(overrides.get("id") or CAMERA_DEF["id"])
    cam_def = {**CAMERA_DEF, "id": cid}
    section = video_spec.video_section({"video": {"storage": str(tmp_path), "cameras": [cam_def]}})
    assert section is not None
    recorder = rec.Recorder(FakeHost(tmp_path), lambda _listener: (lambda: None))
    recorder.storage = tmp_path
    pipeline = CameraPipeline(recorder, section.cameras[0], tmp_path / ".cache")
    recorder.pipelines = {cid: pipeline}
    assert pipeline.record is not None
    if overrides:
        pipeline.record.spec = rec.CameraSpec(**{**pipeline.record.spec.__dict__, **overrides})
    return pipeline.record


def _frame(text: str, at: float) -> dict:
    return {"access": "onvif-aa", "source": "events", "at": at, "data": {"text": text}}


def test_раздел_берёт_только_полные_камеры_с_безопасным_id() -> None:
    section = video_spec.video_section(
        {
            "video": {
                "storage": "/media/video",
                "cameras": [
                    CAMERA_DEF,
                    {"id": "../evil", "streams": {"main": {"name": "x", "source": "rtsp://y"}}, "record": {"stream": "main"}},
                    {"id": "no-source", "streams": {"main": {"name": "x"}}, "record": {"stream": "main"}},
                ],
            }
        }
    )
    assert section is not None
    assert [c.id for c in section.cameras] == ["onvif-aa"]
    assert section.cameras[0].record is not None and section.cameras[0].record.mode == "motion"
    assert video_spec.video_section(None) is None


def test_хранилище_без_диска_не_пишется() -> None:
    # Свой каталог: путь хранилища — только латиница (уходит в ffconcat и строку go2rtc), а в
    # `tmp_path` pytest — имя теста кириллицей.
    # «Диск настроек» — `/proc`: заведомо другое устройство, чем каталог во временной папке.
    folder, other = Path(tempfile.mkdtemp(prefix="rec-")) / "video", Path("/proc")
    assert "нет каталога" in rec.storage_problem(folder, other)
    folder.mkdir()
    assert rec.storage_problem(folder, other) == ""
    # Тот же диск, что настройки дома, — флеш контроллера: только явно, «локальный диск».
    assert "системном диске" in rec.storage_problem(folder, folder.parent)
    assert rec.storage_problem(folder, folder.parent, local=True) == ""
    # Диск монтирует дом — путь обязан быть внутри смонтированной точки.
    assert "не смонтирован" in rec.storage_problem(folder, other, mounted_at=folder.parent)
    assert "не смонтирован" in rec.storage_problem(folder, other, mounted_at=Path("/elsewhere"))
    # Точка, куда дом сам монтирует, — не «папка контроллера»: пропал диск — писали бы на флеш.
    assert "точка, куда дом сам подключает" in rec.storage_problem(storage.MOUNT_POINT / "video", other)
    assert "абсолютный" in rec.storage_problem(Path("video"), other)
    assert "абсолютный" in rec.storage_problem(Path("/media/vid'eo#x"), other)


def test_окно_движения_с_запасом_до_и_после(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    camera.on_event(_frame('<x Name="IsMotion" Value="true"/>', 1000))
    # Открытое окно: всё, что после «начала минус запас», нужно.
    assert camera.wanted(985, 995, now=1005)
    assert not camera.wanted(970, 980, now=1005)
    camera.on_event(_frame('<x Name="IsMotion" Value="false"/>', 1030))
    assert camera.wanted(1045, 1055, now=1100)
    assert not camera.wanted(1060, 1070, now=1100)
    # Чужой источник окно не трогает.
    camera.on_event({**_frame('IsMotion" Value="true', 1200), "access": "other"})
    assert not camera.wanted(1200, 1210, now=1210)


def test_короткое_движение_в_одном_ответе_сохраняется(tmp_path: Path) -> None:
    """«Началось, кончилось» одним ответом (движение между двумя опросами) — окно-точка с запасом."""
    camera = _camera(tmp_path)
    camera.on_event(_frame('IsMotion" Value="true … IsMotion" Value="false', 1000))
    assert camera.windows == [[1000, 1000, 1000]]
    assert camera.wanted(985, 995, now=1100)
    camera.on_event(_frame('IsMotion" Value="false … IsMotion" Value="true', 1050))
    assert camera.windows[-1][1] is None


def test_смены_считаются_только_в_сообщениях_темы_движения(tmp_path: Path) -> None:
    """`State` несут и «темно», и «закрыли объектив»: без темы движения окна нет."""
    camera = _camera(tmp_path, split="NotificationMessage", require=("/Motion<", "MotionAlarm<"))
    dark = '<NotificationMessage><Topic>tns1:VideoSource/ImageTooDark</Topic><x Name="IsMotion" Value="true"/>'
    camera.on_event(_frame(dark, 1000))
    assert camera.windows == []
    motion = '<NotificationMessage><Topic>tns1:VideoSource/MotionAlarm</Topic><x Name="IsMotion" Value="true"/>'
    camera.on_event(_frame(dark + motion, 1010))
    assert camera.windows[-1][:2] == [1010, None]


def test_смена_своей_детекции_открывает_и_закрывает_окно_вызовом(tmp_path: Path) -> None:
    """Конвейер камеры (`video_pipeline.py`) зовёт запись прямо, без подстрок в событии концентратора."""
    sink = _camera(tmp_path)
    sink.motion(True, 1000.0)
    sink.motion(False, 1030.0)
    assert sink.windows == [[1000.0, 1030.0, 1000.0]]
    assert sink.wanted(985.0, 995.0, 1100.0) and not sink.wanted(1060.0, 1070.0, 1100.0)


def test_движение_своей_детекции_открывает_и_закрывает_окно(tmp_path: Path) -> None:
    """Событие дома (`motion.py`) без текста: данные одной строкой JSON — та же сверка подстрок."""
    camera = _camera(tmp_path, events="motion", on=('"state":"start"',), off=('"state":"stop"',))
    own = {"access": "onvif-aa", "source": "motion", "event": "motion"}
    camera.on_event({**own, "at": 1000, "data": {"state": "start", "share": 0.012}})
    assert camera.windows[-1][:2] == [1000, None]
    camera.on_event({**own, "at": 1040, "data": {"share": 0.02, "state": "stop"}})
    assert camera.windows[-1][:2] == [1000, 1040]


def test_сторож_останавливает_запись_без_диска_и_поднимает_с_ним() -> None:
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    recorder = rec.Recorder(FakeHost(folder), lambda _listener: (lambda: None))
    section = video_spec.video_section({"video": {"storage": str(folder), "cameras": [CAMERA_DEF]}})
    assert section is not None
    pipeline = CameraPipeline(recorder, section.cameras[0], folder / ".cache")
    pipeline.run = lambda _record_on: asyncio.sleep(60)  # type: ignore[method-assign]
    recorder.pipelines = {"onvif-aa": pipeline}
    recorder.storage = folder

    async def scenario() -> tuple[str, bool, str, bool, str]:
        # Хранилище на том же диске, что настройки дома (`FakeHost.path`), — системный диск.
        await recorder._check()  # noqa: SLF001
        without = (recorder.why, pipeline.record_on)
        recorder.local = True
        await recorder._check()  # noqa: SLF001
        no_limit = recorder.why
        recorder.limit = 1024**3
        await recorder._check()  # noqa: SLF001
        with_disk = (recorder.why, pipeline.record_on)
        await recorder._stop_all()  # noqa: SLF001
        return (*without, *with_disk, no_limit)

    why_without, on_without, why_with, on_with, no_limit = asyncio.run(scenario())
    assert "системном диске" in why_without and on_without is False
    assert "только с лимитом" in no_limit
    assert why_with == "" and on_with is True


def test_висящая_проба_хранилища_не_плодит_потоков(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ревью хранилища 2026-10-23: `mount(2)` к пропавшему NAS держит поток исполнителя минутами;
    сторож раз в минуту не заводит вторую пробу поверх висящей, а говорит «не отвечает»."""
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    recorder = rec.Recorder(FakeHost(folder), lambda _listener: (lambda: None))
    section = video_spec.video_section({"video": {"storage": str(folder), "cameras": [CAMERA_DEF]}})
    assert section is not None
    pipeline = CameraPipeline(recorder, section.cameras[0], folder / ".cache")
    pipeline.run = lambda _record_on: asyncio.sleep(60)  # type: ignore[method-assign]
    recorder.pipelines = {"onvif-aa": pipeline}
    recorder.storage, recorder.mount = folder, {"type": "nfs", "source": "10.0.0.9:/v"}
    started: list[int] = []
    gate = asyncio.Event()

    async def hanging(func, *args):  # noqa: ANN001, ANN201
        started.append(1)
        await gate.wait()
        return ""

    monkeypatch.setattr(recorder.env, "run", hanging)
    monkeypatch.setattr(rec, "STORAGE_CHECK_S", 0.01)

    async def scenario() -> tuple[int, str]:
        await recorder._check()  # noqa: SLF001
        await recorder._check()  # noqa: SLF001
        why = recorder.why
        gate.set()
        await asyncio.sleep(0)
        await recorder._stop_all()  # noqa: SLF001
        return len(started), why

    count, why = asyncio.run(scenario())
    assert count == 1 and "не отвечает" in why


def test_незакрытое_окно_закрывается_сроком(tmp_path: Path) -> None:
    camera = _camera(tmp_path)
    camera.on_event(_frame('IsMotion" Value="true', 1000))
    camera._expire(1000 + rec.MAX_MOTION_S + 1)  # noqa: SLF001
    assert camera.windows[-1][1] == 1000


def _segment(root: Path, camera: str, epoch: float, length_ms: int = 10_000) -> Path:
    folder = root / camera / rec.day_of(epoch)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%H%M%S', time.gmtime(epoch))}-{length_ms}.mkv"
    path.write_bytes(b"x")
    return path


def test_индекс_и_уборка_по_сроку(tmp_path: Path) -> None:
    now = rec.epoch_of("20261023T120000")
    assert now is not None
    old = _segment(tmp_path, "onvif-aa", now - 5 * 24 * 3600)
    fresh = _segment(tmp_path, "onvif-aa", now - 60)
    camera = _camera(tmp_path)
    camera.index.load()
    found = camera.index.between(now - 120, now)
    assert [(b, n) for b, n, _p in found] == [(now - 60, 10.0)]
    rec.clean(tmp_path, [camera], now)
    assert not old.exists() and fresh.exists()
    # Уборка ведёт индекс сама: удалённый день из него ушёл, диск заново не читается.
    assert [name for name, _f, _l in camera.index.days()] == ["2026-10-23"]


def test_индекс_в_памяти_ведёт_запись_а_не_перечитывает_диск(tmp_path: Path) -> None:
    """Каталог читается один раз; новый кусок и уборка правят индекс, запрос диск не трогает."""
    base = rec.epoch_of("20261023T120000")
    assert base is not None
    _segment(tmp_path, "onvif-aa", base)
    _segment(tmp_path, "onvif-aa", base + 10)
    index = SegmentIndex(tmp_path / "onvif-aa")
    index.load()
    # Кусок, положенный записью, виден без обхода каталога — файла нет вовсе.
    path = index.add(base + 20, 10.0, 5)
    assert path == tmp_path / "onvif-aa" / "2026-10-23" / "120020-10000.mkv"
    assert [b for b, _n, _p in index.between(base + 5, base + 25)] == [base, base + 10, base + 20]
    # Окно, начатое посреди куска, захватывает его; окно до записи — пусто.
    assert [b for b, _n, _p in index.between(base + 25, base + 29)] == [base + 20]
    assert index.between(base - 100, base - 1) == []
    # Куски через полночь — в двух каталогах дней, но один ответ по порядку.
    midnight = rec.epoch_of("20261024T000000")
    assert midnight is not None
    index.add(midnight - 5, 10.0)
    index.add(midnight + 5, 10.0)
    assert [b for b, _n, _p in index.between(midnight - 1, midnight + 1)] == [midnight - 5]
    assert [name for name, _f, _l in index.days()] == ["2026-10-23", "2026-10-24"]
    assert [b for b, _n, _p in index.oldest(2)] == [base, base + 10]
    assert index.forget(base) is None and index.forget(base + 10) is None and index.forget(base + 20) is None
    assert index.forget(midnight - 5) == "2026-10-23"
    assert index.day_names() == ["2026-10-24"]
    # Тот же момент повторно (перезапуск в ту же секунду) — замена, не второй кусок.
    index.add(midnight + 5, 4.0)
    assert [n for _b, n, _p in index.between(midnight, midnight + 20)] == [4.0]


def test_путь_куска_из_индекса_совпадает_с_файлом_после_загрузки(tmp_path: Path) -> None:
    """Объект 2026-10-27: длина в имени шла через дробь и `int` — `8027 / 1000 * 1000` = 8026,99…, и после
    перезапуска HA индекс вёл к `…-8026.mkv` вместо `…-8027.mkv`: сессия крутила отказ ffmpeg без конца."""
    base = rec.epoch_of("20261027T033037")
    assert base is not None
    lengths = [8027, 8029, 10_033, 9_999, 10_001]
    files = [_segment(tmp_path, "onvif-aa", base + 20 * n, length) for n, length in enumerate(lengths)]
    index = SegmentIndex(tmp_path / "onvif-aa")
    index.load()
    assert [p for _b, _n, p in index.between(base, base + 200)] == files
    # Запись кладёт кусок под тем же именем, что потом вернёт загрузка индекса.
    assert index.add(base + 200, 8.027) == tmp_path / "onvif-aa" / "2026-10-27" / "033357-8027.mkv"


def test_загрузка_индекса_одна_и_не_затирает_добавленное(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ревью 2026-10-24: индекс грузят запись камеры, служба и уборка, каждая в своём потоке; вторая
    загрузка присваиванием затирала куски, добавленные записью после ЕЁ обхода. Обход один, `add` ждёт его."""
    import threading

    from mega_home.core import recorder_index

    base = rec.epoch_of("20261023T120000")
    assert base is not None
    _segment(tmp_path, "onvif-aa", base)
    index = SegmentIndex(tmp_path / "onvif-aa")
    entered, release, scans = threading.Event(), threading.Event(), []
    real = recorder_index.scan_day

    def slow(folder: Path) -> list:
        scans.append(folder)
        entered.set()
        release.wait(5)
        return real(folder)

    monkeypatch.setattr(recorder_index, "scan_day", slow)
    loader = threading.Thread(target=index.ensure)
    loader.start()
    assert entered.wait(5)
    others = [threading.Thread(target=index.ensure), threading.Thread(target=index.add, args=(base + 10, 10.0))]
    for thread in others:
        thread.start()
    time.sleep(0.05)  # вторая загрузка и запись уже ждут первую
    release.set()
    for thread in [loader, *others]:
        thread.join(5)
    assert len(scans) == 1
    assert [b for b, _n, _p in index.between(base, base + 20)] == [base, base + 10]


def test_отказ_переноса_не_роняет_разбор_и_кусок_ждёт_в_кэше(tmp_path: Path) -> None:
    """Ревью 2026-10-27: исключение переноса (нет места, EIO, мигание NAS) проходило через разбор в цикл процесса и
    снимало ffmpeg записи — с ним терялся идущий кусок. Теперь отказ — причина в состоянии, кусок ждёт в кэше."""
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    camera = _camera(folder, motion_mode=False)
    camera.rec.local, camera.rec.limit = True, 1024**3
    camera.cache.mkdir(parents=True)
    piece = camera.cache / "20261023T120000.mkv"
    piece.write_bytes(b"x")
    (camera.cache / rec.SEGMENT_LIST).write_text(f"{piece},0.000000,10.000000\n")

    def broken(*_args: object) -> None:
        raise OSError(5, "Input/output error")

    camera._save = broken  # type: ignore[method-assign]  # noqa: SLF001
    asyncio.run(camera.collect())
    assert piece.exists() and camera.saved == 0
    assert "не сохранился" in camera.why and "Input/output error" in camera.why


@pytest.mark.real_readable
def test_нечитаемый_кусок_не_в_архив_а_отметкой(tmp_path: Path) -> None:
    """Кусок без единого кадра видео в архив не кладётся: сессия на нём вставала бы. На его месте — отметка
    «повреждено» в каталоге дня (лента жильца красит её красным), счётчик — в состоянии записи (дом 0.6.14+)."""
    from mega_home.core import recorder_damage

    if not shutil.which("ffprobe"):
        pytest.skip("нужен ffprobe")
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    camera = _camera(folder, motion_mode=False)
    camera.rec.local, camera.rec.limit = True, 1024**3
    camera.cache.mkdir(parents=True)
    piece = camera.cache / "20261023T120000.mkv"
    piece.write_bytes(b"not a video")
    (camera.cache / rec.SEGMENT_LIST).write_text(f"{piece},0.000000,10.000000\n")
    camera.rec.problem = lambda: ""  # type: ignore[method-assign]
    asyncio.run(camera.collect())
    assert not piece.exists() and camera.saved == 0 and camera.damaged == 1 and camera.state()["damaged"] == 1
    assert camera.state()["damagedAt"] is not None
    start = rec.epoch_of("20261023T120000")
    assert start is not None
    day = camera.index.root / rec.day_of(start)
    assert recorder_damage.read([day], start - 1, start + 20) == [[int(start * 1000), int((start + 10) * 1000)]]


def test_сброс_кэша_не_трогает_переносимый_кусок(tmp_path: Path) -> None:
    """Сброс кэша в памяти удалял самый старый кусок — тот самый, что переносился на медленное хранилище."""
    from mega_home.core.recorder_cache import shed

    pieces = []
    for n in range(5):
        piece = tmp_path / f"20261023T1200{n}0.mkv"
        piece.write_bytes(b"x" * 100)
        pieces.append(piece)
    assert shed(tmp_path, 150, busy=pieces[0].name) == 2
    assert [p.exists() for p in pieces] == [True, False, False, True, True]


def test_готовность_и_длительность_куска_по_списку_ffmpeg(tmp_path: Path) -> None:
    """ffmpeg сам пишет список готовых кусков (`-segment_list`, CSV): кусок берётся, когда он
    в списке, длительность — оттуда, ffprobe на каждый кусок не зовётся."""
    # Свой каталог (латиницей — путь хранилища) и «локальный диск» с лимитом: иначе `_save` откажет.
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    camera = _camera(folder, motion_mode=False)
    camera.rec.local, camera.rec.limit = True, 1024**3
    camera.cache.mkdir(parents=True)
    listing = camera.cache / rec.SEGMENT_LIST
    for stamp in ("20261023T120000", "20261023T120010", "20261023T120020"):
        (camera.cache / f"{stamp}.mkv").write_bytes(b"x")
    listing.write_text(f"{camera.cache}/20261023T120000.mkv,0.000000,10.040000\n")
    probed: list[Path] = []

    async def probe(path: Path) -> float:
        probed.append(path)
        return 7.0

    camera.rec.probe = probe  # type: ignore[method-assign]
    asyncio.run(camera._collect())  # noqa: SLF001
    day = folder / "onvif-aa" / "2026-10-23"
    assert sorted(p.name for p in day.iterdir()) == ["120000-10040.mkv"]
    assert probed == [] and camera.saved == 1
    # Список дописан — дочитывается с прошлого места; неполная строка ждёт следующего раза.
    with listing.open("a") as handle:
        handle.write(f"{camera.cache}/20261023T120010.mkv,10.040000,20.000000\n{camera.cache}/2026")
    asyncio.run(camera._collect())  # noqa: SLF001
    assert sorted(p.name for p in day.iterdir()) == ["120000-10040.mkv", "120010-9960.mkv"]
    # Остановка: кусок, не закрытый в список, измеряет ffprobe.
    asyncio.run(camera._collect(final=True))  # noqa: SLF001
    assert [p.name for p in probed] == ["20261023T120020.mkv"]
    assert "120020-7000.mkv" in {p.name for p in day.iterdir()}
    assert [b for b, _n, _p in camera.index.between(0, 2e9)] == [rec.epoch_of("20261023T120000"), rec.epoch_of("20261023T120010"), rec.epoch_of("20261023T120020")]


def test_уборка_сносит_превью_дня_и_считает_его_в_объёме(tmp_path: Path) -> None:
    now = rec.epoch_of("20261023T120000")
    assert now is not None
    old = _segment(tmp_path, "onvif-aa", now - 5 * 24 * 3600)
    (old.parent / "preview").mkdir()
    (old.parent / "preview" / "120000-600000.mp4").write_bytes(b"p")
    camera = _camera(tmp_path)
    camera.previews.load()
    assert camera.previews.between(0, 2e9)
    rec.clean(tmp_path, [camera], now)
    assert not old.parent.exists() and camera.previews.between(0, 2e9) == []
    # Объём дня после перезапуска (индекс с диска) — куски и превью дня: лимит считает всё, что лежит.
    pieces = [_segment(tmp_path, "onvif-aa", now - 3600 + 10 * i) for i in range(61)]
    for piece in pieces:
        piece.write_bytes(b"x" * 100)
    (pieces[0].parent / "preview").mkdir()
    (pieces[0].parent / "preview" / "110000-600000.mp4").write_bytes(b"p" * 50)
    camera = _camera(tmp_path)
    camera.index.load(sizes=True)
    assert camera.index.size() == 61 * 100 + 50
    rec.clean(tmp_path, [camera], now, limit=61 * 100)
    assert [p.exists() for p in pieces] == [False] * 60 + [True]


def test_первичное_состояние_подписки_окна_не_открывает(tmp_path: Path) -> None:
    """`PropertyOperation="Initialized"` — состояние на момент входа в подписку, не смена: без
    `skip` каждый вход (перезапуск дома) с «движения нет» давал окно-точку и 30 с лишней записи."""
    camera = _camera(tmp_path, split="NotificationMessage", skip=('PropertyOperation="Initialized"',))
    initial = '<NotificationMessage><Message PropertyOperation="Initialized"><x Name="IsMotion" Value="false"/>'
    camera.on_event(_frame(initial, 1000))
    assert camera.windows == []
    changed = '<NotificationMessage><Message PropertyOperation="Changed"><x Name="IsMotion" Value="true"/>'
    camera.on_event(_frame(initial + changed, 1010))
    assert camera.windows[-1][:2] == [1010, None]


def test_лимит_локального_диска_убирает_старое(tmp_path: Path) -> None:
    now = rec.epoch_of("20261023T120000")
    assert now is not None
    pieces = [_segment(tmp_path, "onvif-aa", now - 3600 * h) for h in (50, 30, 1)]
    for piece in pieces:
        piece.write_bytes(b"x" * 1000)
    rec.clean(tmp_path, [_camera(tmp_path)], now, limit=2500)
    # Сверх лимита — самые старые сутки первыми, свежие остаются.
    assert [p.exists() for p in pieces] == [False, True, True]


def test_лимит_убирает_самые_старые_куски_а_не_сутки_первой_камеры(tmp_path: Path) -> None:
    """.102 2026-10-27: камера выбиралась по имени самого старого дня, при равенстве — первая в списке, и она теряла
    все сутки, пока у второй лежали куски того же дня старше (у «Домофона» архив начинался ровно с 00:00 UTC)."""
    now = rec.epoch_of("20261026T200000")
    assert now is not None
    first, second = _camera(tmp_path), _camera(tmp_path, id="onvif-bb")
    late = [_segment(tmp_path, "onvif-aa", now - 10 * 3600 + 10 * i) for i in range(61)]
    early = [_segment(tmp_path, "onvif-bb", now - 18 * 3600 + 10 * i) for i in range(61)]
    for piece in late + early:
        piece.write_bytes(b"x" * 100)
    for camera in (first, second):
        camera.index.load(sizes=True)
    rec.clean(tmp_path, [first, second], now, limit=122 * 100 - 100)
    assert all(p.exists() for p in late)
    assert [p.exists() for p in early] == [False] * 60 + [True]


def test_служба_отдаёт_состояние_камер_с_часами_дома_только_менеджеру(tmp_path: Path) -> None:
    """.102, ночь на 2026-10-27: читатель камеры 8 ч крутил отказ, а менеджер молчал — состояние камер жило только в
    диагностике HA. `/state` — то же состояние записи с часами дома (по ним менеджер судит о свежести кадра)."""
    from mega_home.core.recorder_api import _installer_only

    camera = _camera(tmp_path)
    recorder = camera.rec

    async def scenario() -> dict:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                return await (await client.get("/state")).json()
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    before = time.time()
    state = asyncio.run(scenario())
    assert before <= state["now"] <= time.time()
    assert "onvif-aa" in state["cameras"]
    assert _installer_only("path", "/state") is not None


def test_служба_отдаёт_дни_и_участки(tmp_path: Path) -> None:
    base = rec.epoch_of("20261023T120000")
    assert base is not None
    for offset in (0, 10, 20, 60, 6 * 3600):
        _segment(tmp_path, "onvif-aa", base + offset)
    camera = _camera(tmp_path)
    recorder = camera.rec
    (tmp_path / ".cache").mkdir(exist_ok=True)

    async def scenario() -> tuple[dict, dict, int, dict, int, int]:
        runner = await start_api(recorder)
        try:
            port = services.resolve(rec.SERVICE)
            assert port
            async with TestClient(TestServer(runner.app)) as client:
                days = await (await client.get("/days?camera=onvif-aa")).json()
                # Сутки зрителя UTC+13 (полдень UTC — уже следующие местные сутки).
                local = await (await client.get("/days?camera=onvif-aa&offset=46800")).json()
                frame = (await client.get(f"/frame?camera=onvif-aa&at={int((base + 3600) * 1000)}")).status
                segments = await (await client.get(f"/segments?camera=onvif-aa&from={base}&to={base + 120}")).json()
                legacy_playlist = (await client.post(f"/playlist?camera=onvif-aa&at={int((base + 15) * 1000)}")).status
                foreign = (await client.get("/days?camera=chuzhaya")).status
                return days, segments, foreign, local, frame, legacy_playlist
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    days, segments, foreign, local, frame, legacy_playlist = asyncio.run(scenario())
    assert days == {"days": ["2026-10-23"]}
    ms = int(base * 1000)
    # Три куска подряд — один участок, кусок через 30 с пустоты — второй.
    assert segments["segments"][:2] == [[ms, ms + 30_000], [ms + 60_000, ms + 70_000]]
    assert segments["damaged"] == []
    # Форма ответа — ключ в ключ с образцом контракта: его разбирает лента бандла (`recorder-archive.ts`).
    contract = json.loads((Path(__file__).parents[1] / "custom_components/mega_home/contracts/recorder-segments.json").read_text())
    assert set(segments) == set(contract) - {"_"}
    assert local == {"days": ["2026-10-24"]}
    assert frame == 404 and foreign == 404 and legacy_playlist == 404


def test_одна_проба_сегмента_и_застывший_звук(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mega_home.core import recorder_api

    clip = tmp_path / "real.mkv"
    clip.write_bytes(b"hdr")
    calls: list[tuple] = []

    class _Proc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return json.dumps({
                "packets": [
                    {"codec_type": "audio", "pts_time": "100.0", "flags": "K__"},
                    {"codec_type": "audio", "pts_time": "100.0", "flags": "K__"},
                    {"codec_type": "video", "pts_time": "100.0", "flags": "K__"},
                    {"codec_type": "video", "pts_time": "102.0", "flags": "K__"},
                ]
            }).encode(), b""

    async def fake_exec(*argv, **_kwargs):  # noqa: ANN002, ANN003
        calls.append(argv)
        return _Proc()

    class _Env:
        async def run(self, func, *args):  # noqa: ANN001, ANN201
            return "/usr/bin/ffprobe" if func is shutil.which else func(*args)

    class _Rec:
        env = _Env()

    monkeypatch.setattr(recorder_api.asyncio, "create_subprocess_exec", fake_exec)
    rec_obj = _Rec()
    assert asyncio.run(recorder_api.has_video(rec_obj, clip)) is True
    assert asyncio.run(recorder_api.video_start(rec_obj, clip)) == pytest.approx(100.0)
    # Одинаковые метки звука (застыл) отвергаются, хотя разница с видео 0 с.
    assert asyncio.run(recorder_api.has_audio(rec_obj, clip)) is False
    assert asyncio.run(recorder_api.keyframe_before(rec_obj, clip, 2.5)) == pytest.approx(2.0)
    # Все 4 проверки уложились в ОДИН запуск ffprobe благодаря LRU-кэшу.
    assert len(calls) == 1


def test_кадр_учитывает_смещение_начала_видео(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mega_home.core import recorder_api

    base = rec.epoch_of("20261023T120000")
    assert base is not None
    clip = _segment(tmp_path, "onvif-aa", base)
    camera = _camera(tmp_path)
    seen: list[tuple] = []

    class _Proc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"\xff\xd8jpeg\xff\xd9", b""

    async def fake_exec(*argv, **_kwargs):  # noqa: ANN002, ANN003
        seen.append(argv)
        return _Proc()

    async def fake_start(_rec: Any, _path: Any) -> float:
        return 1000.0

    monkeypatch.setattr(recorder_api.asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(recorder_api, "video_start", fake_start)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    async def scenario() -> int:
        runner = await start_api(camera.rec)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                return (await client.get(f"/frame?camera=onvif-aa&at={int((base + 3) * 1000)}")).status
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    assert asyncio.run(scenario()) == 200 and clip.exists()
    assert seen[0][seen[0].index("-ss") + 1] == "1003.000"


def test_ошибка_чтения_повреждений_не_роняет_сегменты(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    day = tmp_path / "onvif-aa" / "2026-10-23"
    day.mkdir(parents=True)
    bad = day / recorder_damage.FILE
    bad.write_bytes(b"\xff\xfe\xfd")  # невалидный utf-8 вызывает UnicodeDecodeError (наследник ValueError/OSError?)
    assert recorder_damage.read([day], 0, 1e12) == []
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("EIO")))
    assert recorder_damage.read([day], 0, 1e12) == []


def test_без_раздела_записи_нет(tmp_path: Path) -> None:
    host = FakeHost(tmp_path)
    recorder = rec.Recorder(host, lambda _listener: (lambda: None))
    recorder.apply({"video": None})
    recorder.apply({"video": None})
    # Служба — сразу и одна (хранилище выбирают до записи), раздел без смены — не пересобирается.
    assert host.spawned == ["mega_home: служба записи", "mega_home: запись камер"]
    assert recorder.state()["enabled"] is False
    assert os.listdir(tmp_path) == []


def test_ключевой_кадр_до_метки(tmp_path: Path) -> None:
    """`inpoint` встаёт на ключевой кадр, а не между ними: копия потока всё равно начнётся с него, и
    `startMs` обязан назвать это время."""
    from mega_home.core.recorder_api import _keyframe_before

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("нужны ffmpeg и ffprobe")
    clip = tmp_path / "c.mkv"
    import subprocess

    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-t", "12", "-c:v", "libx264",
         "-g", "40", "-keyint_min", "40", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )

    class _Env:
        async def run(self, func, *args):
            return func(*args)

    class _Rec:
        env = _Env()

    snapped = asyncio.run(_keyframe_before(_Rec(), clip, 6.3))
    assert snapped == pytest.approx(4.0, abs=0.01)
    assert asyncio.run(_keyframe_before(_Rec(), clip, 8.0)) == pytest.approx(8.0, abs=0.01)
    # Нечитаемый файл — прежнее поведение: метка как есть.
    assert asyncio.run(_keyframe_before(_Rec(), tmp_path / "нет.mkv", 6.3)) == 6.3


def test_звук_в_куске_по_его_пакетам(tmp_path: Path) -> None:
    """Сессия без звука, если пакетов звука в записи нет (`has_audio`): иначе ffmpeg ждал бы звук ~30 с."""
    from mega_home.core.recorder_api import has_audio

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("нужны ffmpeg и ffprobe")
    import subprocess

    video = ["-f", "lavfi", "-i", "testsrc=size=160x90:rate=10"]
    sound, mute = tmp_path / "sound.mkv", tmp_path / "mute.mkv"
    subprocess.run([ffmpeg, "-v", "error", "-y", *video, "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono", "-t", "2",
                    "-c:v", "libx264", "-c:a", "pcm_alaw", str(sound)], check=True)
    subprocess.run([ffmpeg, "-v", "error", "-y", *video, "-t", "2", "-c:v", "libx264", str(mute)], check=True)

    class _Env:
        async def run(self, func, *args):
            return func(*args)

    class _Rec:
        env = _Env()

    assert asyncio.run(has_audio(_Rec(), sound)) is True
    assert asyncio.run(has_audio(_Rec(), mute)) is False
    # Не прочитали — звук есть: так играли и раньше.
    assert asyncio.run(has_audio(_Rec(), tmp_path / "нет.mkv")) is True


def test_звук_с_застывшими_метками_не_годится_а_время_куска_от_видео(tmp_path: Path) -> None:
    """EYEPLUS «Гостиная» (.90.250, 2026-10-30): метки звука застыли, видео куска на 40 000 с позже первого звука.
    Такой звук — не звук (`has_audio`), а начало куска и ключевые кадры считаются от первого кадра видео."""
    from mega_home.core.recorder_api import _keyframe_before, has_audio, video_start

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("нужны ffmpeg и ffprobe")
    import subprocess

    skewed = tmp_path / "skewed.mkv"
    subprocess.run([ffmpeg, "-v", "error", "-y", "-itsoffset", "1000", "-f", "lavfi", "-t", "4", "-i", "testsrc=size=160x90:rate=10",
                    "-f", "lavfi", "-t", "4", "-i", "anullsrc=r=8000:cl=mono", "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
                    "-g", "20", "-c:a", "pcm_alaw", str(skewed)], check=True)

    class _Env:
        async def run(self, func, *args):
            return func(*args)

    class _Rec:
        env = _Env()

    assert asyncio.run(has_audio(_Rec(), skewed)) is False
    assert asyncio.run(video_start(_Rec(), skewed)) == pytest.approx(1000.0, abs=0.1)
    # Ключевые кадры — раз в 2 с от начала ВИДЕО: на 2,7 с — кадр 2 с, а не «не нашли».
    assert asyncio.run(_keyframe_before(_Rec(), skewed, 2.7)) == pytest.approx(2.0, abs=0.05)


def test_ключевой_кадр_ищется_по_пакетам_без_декода(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Перемотка ждёт ответ: `frame=` заставлял ffprobe декодировать до 12 с видео — 2,5 с на кусок 720p
    (живой прогон сессии 2026-10-26), флаг ключевого кадра есть у пакета без декода."""
    from mega_home.core import recorder_api

    seen: list[tuple] = []

    class _Proc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return b'{"packets": [{"pts_time": "2.0", "flags": "K__"}, {"pts_time": "2.1", "flags": "___"}], "format": {"start_time": "0.0"}}', b""

    async def fake_exec(*argv, **_kwargs):  # noqa: ANN002, ANN003
        seen.append(argv)
        return _Proc()

    class _Env:
        async def run(self, func, *args):  # noqa: ANN001, ANN201
            return "/usr/bin/ffprobe" if func is shutil.which else func(*args)

    class _Rec:
        env = _Env()

    monkeypatch.setattr(recorder_api.asyncio, "create_subprocess_exec", fake_exec)
    assert asyncio.run(recorder_api.keyframe_before(_Rec(), tmp_path / "c.mkv", 2.5)) == pytest.approx(2.0)
    entries = seen[0][seen[0].index("-show_entries") + 1]
    assert entries.startswith("packet=") and "frame=" not in entries


def test_сутки_из_одного_превью_уходят_по_сроку(tmp_path: Path) -> None:
    """Превью пишется всегда, и у суток без движения кусков нет: индекс кусков их не знает, а уборка
    по сроку обязана снести и их."""
    now = rec.epoch_of("20261023T120000")
    assert now is not None
    day = tmp_path / "onvif-aa" / "2026-10-17" / "preview"
    day.mkdir(parents=True)
    (day / "120000-600000.mp4").write_bytes(b"p")
    rec.clean(tmp_path, [_camera(tmp_path)], now)
    assert not day.parent.exists()


def test_молодой_кусок_без_движения_не_забывается_и_уходит_когда_созрел(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Объект 192.168.90.250, 2026-10-25: кусок «по движению», закрытый только что и без окна движения,
    выпадал из списка готовых ДО решения и больше не разбирался — кэш в памяти копил каждый такой кусок
    до перезапуска ffmpeg (по ~6000 на камеру, 3,1 ГБ, HA в свопе). Теперь он остаётся и уходит, созрев."""
    camera = _camera(tmp_path)
    camera.cache.mkdir(parents=True)
    name = "20261023T120000.mkv"
    (camera.cache / name).write_bytes(b"x")
    (camera.cache / rec.SEGMENT_LIST).write_text(f"{camera.cache}/{name},0.000000,10.000000\n")
    start = rec.epoch_of("20261023T120000") or 0.0
    monkeypatch.setattr(rec.time, "time", lambda: start + 11)
    asyncio.run(camera._collect())  # noqa: SLF001
    assert (camera.cache / name).exists() and camera.dropped == 0
    monkeypatch.setattr(rec.time, "time", lambda: start + 60)
    asyncio.run(camera._collect())  # noqa: SLF001
    assert not (camera.cache / name).exists() and camera.dropped == 1
    assert camera._listed == {}  # noqa: SLF001


def test_перенос_не_ждёт_хранилище_без_срока_и_не_плодит_потоков(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Зависший перенос в сетевую папку не держит весь разбор камеры: куски ждут в кэше, второй перенос
    поверх висящего не заводится, а вернувшийся — доделывается."""
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    camera = _camera(folder, motion_mode=False)
    camera.rec.local, camera.rec.limit = True, 1024**3
    camera.cache.mkdir(parents=True)
    name = "20261023T120000.mkv"
    (camera.cache / name).write_bytes(b"x")
    (camera.cache / rec.SEGMENT_LIST).write_text(f"{camera.cache}/{name},0.000000,10.000000\n")
    monkeypatch.setattr(recorder_sink, "SAVE_TIMEOUT_S", 0.05)
    started: list[int] = []
    gate = asyncio.Event()
    real = camera.rec.env.run

    async def run(func, *args):  # noqa: ANN001, ANN201
        if getattr(func, "__name__", "") == "_save":
            started.append(1)
            await gate.wait()
        return await real(func, *args)

    camera.rec.env.run = run  # type: ignore[method-assign]

    async def scenario() -> None:
        await camera._collect()  # noqa: SLF001
        assert "не отвечает" in camera.why and (camera.cache / name).exists()
        await camera._collect()  # noqa: SLF001
        assert len(started) == 1
        gate.set()
        await asyncio.sleep(0.05)
        await camera._collect()  # noqa: SLF001

    asyncio.run(scenario())
    assert camera.saved == 1 and camera.why == "" and not (camera.cache / name).exists()


def test_кусок_с_прыгнувшими_метками_не_ложится_в_индекс(tmp_path: Path) -> None:
    """Замер 2026-10-25: после обрыва RTP список ffmpeg назвал кусок длиной 10 часов (`002608-35965824.mkv`);
    окна поиска индекса знают куски до минуты. Длину перемеряет ffprobe; не годится — кусок отбрасывается."""
    folder = Path(tempfile.mkdtemp(prefix="rec-"))
    camera = _camera(folder, motion_mode=False)
    camera.rec.local, camera.rec.limit = True, 1024**3
    camera.cache.mkdir(parents=True)
    names = ["20261023T120000.mkv", "20261023T120010.mkv"]
    for name in names:
        (camera.cache / name).write_bytes(b"x")
    (camera.cache / rec.SEGMENT_LIST).write_text("".join(f"{camera.cache}/{n},0.0,35965.8\n" for n in names))
    answers = iter([9.5, 36000.0])

    async def probe(path: Path) -> float:
        return next(answers)

    camera.rec.probe = probe  # type: ignore[method-assign]
    asyncio.run(camera._collect())  # noqa: SLF001
    day = folder / "onvif-aa" / "2026-10-23"
    assert [p.name for p in day.iterdir()] == ["120000-9500.mkv"]
    assert camera.saved == 1 and camera.dropped == 1


def test_предел_кэша_считается_по_месту_а_не_задан_числом() -> None:
    """Железо заранее неизвестно: нужное кэшу — из потока камеры, отдаваемое — из доступной памяти."""
    from mega_home.core import recorder_cache as cache

    mb = 1024**2
    # Поток 0,5 МБ/с, кусок ждёт решения 30 с и переноса 30 с, запас на всплески ×3.
    need = cache.cap_bytes(0.5 * mb, 30, 2, None)
    assert need == int(0.5 * mb * 60 * cache.BURST)
    # Поток не промерен — допущение на камеру; памяти не знаем — только оно.
    assert cache.cap_bytes(0, 30, 2, None) == cache.RAM_PER_CAMERA
    # Памяти много — решает поток; мало — доля памяти на камеру; совсем мало — пол.
    assert cache.cap_bytes(0.5 * mb, 30, 2, 64 * 1024 * mb) == need
    assert cache.cap_bytes(0.5 * mb, 30, 2, 400 * mb) == int(400 * mb * cache.MEMORY_SHARE / 2)
    assert cache.cap_bytes(0.5 * mb, 30, 2, 100 * mb) == cache.FLOOR
    assert cache.cap_bytes(1e-3, 1, 2, None) == cache.FLOOR


def test_доступная_память_берёт_меньшее_из_хоста_и_лимита(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mega_home.core import recorder_cache as cache

    meminfo, cmax, ccur = tmp_path / "meminfo", tmp_path / "max", tmp_path / "current"
    meminfo.write_text("MemTotal: 8000000 kB\nMemAvailable:    2048000 kB\n")
    monkeypatch.setattr(cache, "MEMINFO", meminfo)
    monkeypatch.setattr(cache, "CGROUP_MAX", cmax)
    monkeypatch.setattr(cache, "CGROUP_CURRENT", ccur)
    assert cache.memory_available() == 2048000 * 1024  # лимита нет — `memory.max` не читается
    cmax.write_text("max\n")
    assert cache.memory_available() == 2048000 * 1024
    cmax.write_text(str(1000 * 1024**2))
    ccur.write_text(str(400 * 1024**2))
    assert cache.memory_available() == 600 * 1024**2
    meminfo.unlink()
    cmax.unlink()
    assert cache.memory_available() is None
    # Память есть, но под запуск не хватает — кэш на диске хранилища.
    meminfo.write_text("MemAvailable: 100000 kB\n")
    assert cache.ram_fits(2, 10 * 1024**3) is False
    assert cache.ram_fits(2, 10 * 1024**2) is False  # и `/dev/shm` мал


def test_сброс_кэша_держит_предел_и_не_трогает_два_новых_куска(tmp_path: Path) -> None:
    from mega_home.core import recorder_cache as cache

    for index in range(6):
        (tmp_path / f"2026102312{index:02d}00.mkv").write_bytes(b"x" * 1000)
    (tmp_path / "segments.csv").write_text("не кусок")
    assert cache.shed(tmp_path, 3500) == 3
    assert sorted(p.name for p in tmp_path.glob("*.mkv")) == [f"2026102312{i:02d}00.mkv" for i in (3, 4, 5)]
    # Предел меньше двух новых вместе — старше них всё, но двое остаются.
    assert cache.shed(tmp_path, 10) == 1
    assert len(list(tmp_path.glob("*.mkv"))) == 2
    assert cache.shed(tmp_path / "нет", 10) == 0


def test_служба_открывает_двигает_и_закрывает_сессию(tmp_path: Path) -> None:
    """Контракт с бандлом: `POST /sessions`, `/seek`, `/pause`, `DELETE`; чужая сессия — 404 словами."""
    from mega_home.core import recorder_session as rs

    base = rec.epoch_of("20261023T120000")
    assert base is not None
    for offset in (0, 10, 20):
        _segment(tmp_path, "onvif-aa", base + offset)

    class _Go2rtc:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def _answer(self, url: str) -> Any:
            self.calls.append(url)

            class _A:
                status = 200

                async def __aenter__(self) -> Any:
                    return self

                async def __aexit__(self, *_args: object) -> None:
                    return None

            return _A()

        put = delete = _answer

    camera = _camera(tmp_path)
    recorder = camera.rec
    recorder.env = FakeHost(tmp_path, _Go2rtc())

    async def keyframe(_rec: Any, _path: Any, offset: float) -> float:
        return offset

    async def spawn(*_argv: str, **_kwargs: Any) -> Any:
        raise AssertionError("без зрителя ffmpeg не запускается")

    recorder.sessions = rs.PlaybackSessions(recorder, lambda: 1, spawn=spawn, keyframe=keyframe)

    async def scenario() -> tuple[dict, dict, int, int, dict, int, int]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                opened = await (await client.post(f"/sessions?camera=onvif-aa&at={int((base + 5) * 1000)}")).json()
                moved = await (await client.post(f"/sessions/{opened['id']}/seek?at={int((base + 15) * 1000)}")).json()
                # ⚠ Записи за меткой нет — НЕ 404: 404 у перемотки значит «сессии нет», и бандл открыл бы новую.
                void = (await client.post(f"/sessions/{opened['id']}/seek?at=1000")).status
                assert void == 416
                paused = (await client.post(f"/sessions/{opened['id']}/pause")).status
                closed = (await client.delete(f"/sessions/{opened['id']}")).status
                gone = await (await client.post(f"/sessions/{opened['id']}/seek?at=1")).json()
                gone_status = (await client.post(f"/sessions/{opened['id']}/seek?at=1")).status
                empty = (await client.post("/sessions?camera=onvif-aa&at=1000")).status
                # Все места камеры заняты смотрящими — 429 с причиной, а не вытеснение чужого просмотра.
                for _ in range(3):
                    opened_more = await (await client.post(f"/sessions?camera=onvif-aa&at={int((base + 5) * 1000)}")).json()
                    recorder.sessions.sessions[opened_more["id"]].reader = object()  # type: ignore[assignment]
                busy = await client.post(f"/sessions?camera=onvif-aa&at={int((base + 5) * 1000)}")
                return opened, moved, paused, closed, gone, gone_status, empty, (busy.status, await busy.json())
        finally:
            await recorder.sessions.close_all()
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    opened, moved, paused, closed, gone, gone_status, empty, busy = asyncio.run(scenario())
    assert opened["stream"] == f"play_{opened['id']}" and opened["startMs"] == int((base + 5) * 1000)
    assert moved == {"startMs": int((base + 15) * 1000)}
    assert (paused, closed, gone_status, empty) == (200, 200, 404, 404)
    assert gone == {"error": "сессии нет"}
    assert busy[0] == 429 and "уже смотрят" in busy[1]["error"]


def test_поток_сессии_закрыт_для_телефона() -> None:
    from mega_home.core import recorder_api

    assert recorder_api._installer_only("path", "/sessions/abc.ts") is not None  # noqa: SLF001
    assert recorder_api._installer_only("path", "/sessions/abc/seek?at=1") is None  # noqa: SLF001
    assert recorder_api._installer_only("path", "/latest?camera=x") is None  # noqa: SLF001


def test_последний_кадр_камеры(tmp_path: Path) -> None:
    """Плитка, кадр события и маска — последний кадр конвейера из памяти; кадра нет — 404."""
    recorder = rec.Recorder(FakeHost(tmp_path), lambda _listener: (lambda: None))
    asyncio.run(recorder.reconfigure({"video": {"storage": str(tmp_path), "cameras": [
        {"id": "onvif-aa", "streams": {"main": {"name": "a", "source": "rtsp://x"}}, "detect": {"stream": "main"}},
    ]}}))

    async def scenario() -> tuple[int, int, bytes, str]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                before = (await client.get("/latest?camera=onvif-aa")).status
                frame = recorder.pipelines["onvif-aa"].frame
                frame.feed(b"\xff\xd8jpeg\xff\xd9")
                answer = await client.get("/latest?camera=onvif-aa")
                result = (before, answer.status, await answer.read(), answer.headers.get("Cache-Control", ""))
                # Ревью 2026-10-27: читатель мёртв — кадр часовой давности отдавался как живой (плитка «живая», кадр к
                # звонку — старый). Старше срока — 404, тот, кто просит, берёт другой путь.
                frame._last = (frame._last[0], time.time() - 3600)  # noqa: SLF001
                stale = (await client.get("/latest?camera=onvif-aa")).status
                return (*result, stale)
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    before, status, body, cache, stale = asyncio.run(scenario())
    assert (before, status, body) == (404, 200, b"\xff\xd8jpeg\xff\xd9")
    assert cache == "private, max-age=2"
    assert stale == 404


def test_spans_совпадает_со_склейкой_between(tmp_path: Path) -> None:
    """`SegmentIndex.spans()` даёт тот же результат, что обход `between()`, не создавая `Path`."""
    base = rec.epoch_of("20261023T235930")
    assert base is not None
    index = SegmentIndex(tmp_path / "cam")
    for offset, dur in ((0, 10.0), (10, 10.0), (20, 11.0), (45, 10.0), (80, 10.0)):
        index.add(base + offset, dur, 100)
    found = index.between(base + 5, base + 90)
    expected: list[list[int]] = []
    for b, n, _p in found:
        if expected and b * 1000 - expected[-1][1] <= 1500:
            expected[-1][1] = max(expected[-1][1], int((b + n) * 1000))
        else:
            expected.append([int(b * 1000), int((b + n) * 1000)])
    assert index.spans(base + 5, base + 90, 1.5) == expected


def test_atomic_move_и_перенос_через_разные_фс(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    from mega_home.core import recorder_index

    src, dst = tmp_path / "a.mkv", tmp_path / "dir" / "b.mkv"
    dst.parent.mkdir(parents=True)
    src.write_bytes(b"same-fs")
    recorder_index.atomic_move(src, dst)
    assert not src.exists() and dst.read_bytes() == b"same-fs"

    src2, dst2 = tmp_path / "c.mkv", tmp_path / "dir" / "d.mkv"
    src2.write_bytes(b"cross-fs")
    real_replace = recorder_index.os.replace
    calls = 0

    def flaky_replace(a: Any, b: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_replace(a, b)

    monkeypatch.setattr(recorder_index.os, "replace", flaky_replace)
    recorder_index.atomic_move(src2, dst2)
    assert not src2.exists() and dst2.read_bytes() == b"cross-fs"
    assert not list(dst2.parent.glob(".*.tmp"))


def test_collect_пропускает_обход_кэша_без_новых_строк(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = Path(tempfile.mkdtemp(prefix="rec-skip-"))
    camera = _camera(folder, motion_mode=False)
    camera.rec.local, camera.rec.limit = True, 1024**3
    camera.cache.mkdir(parents=True)
    scans = 0
    real_scan = camera._scan_cache  # noqa: SLF001

    def counted() -> list:
        nonlocal scans
        scans += 1
        return real_scan()

    monkeypatch.setattr(camera, "_scan_cache", counted)
    asyncio.run(camera.collect())
    assert scans == 0
    piece = camera.cache / "20261023T120000.mkv"
    piece.write_bytes(b"x")
    (camera.cache / rec.SEGMENT_LIST).write_text(f"{piece},0.0,10.0\n")
    asyncio.run(camera.collect())
    assert scans == 1 and camera.saved == 1


def test_кэш_закрытых_суток_и_очистка_временных_списков(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mega_home.core import activity, recorder_index

    day = tmp_path / "cam" / "2020-01-01"
    recorder_damage.append(day, 1577836800.0, 1577836810.0)
    activity.append(day, [(1577836800, 0.5)])
    assert recorder_damage.read([day], 0, 2e9) == [[1577836800000, 1577836810000]]
    assert activity.read(day, 0, 2e9) == [(1577836800, 0.5)]
    # Повторное чтение закрытых суток берётся из кэша даже при промахе чтения с диска.
    monkeypatch.setattr(Path, "read_text", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("ожидался кэш суток")))
    assert recorder_damage.read([day], 0, 2e9) == [[1577836800000, 1577836810000]]
    assert activity.read(day, 0, 2e9) == [(1577836800, 0.5)]
    monkeypatch.undo()
    recorder_index.invalidate_day(day)
    # Чистка PLAY_DIR внутри clean(): старый ffconcat уходит, свежий остаётся.
    play_dir = tmp_path / "play_tmp"
    play_dir.mkdir()
    old_pl, fresh_pl = play_dir / "old.ffconcat", play_dir / "fresh.ffconcat"
    old_pl.write_text("x")
    fresh_pl.write_text("y")
    now = rec.epoch_of("20261023T120000") or 0.0
    os.utime(old_pl, (now - 7 * 3600, now - 7 * 3600))
    os.utime(fresh_pl, (now - 60, now - 60))
    monkeypatch.setattr(recorder_index, "PLAY_DIR", play_dir)
    rec.clean(tmp_path, [], now)
    assert not old_pl.exists() and fresh_pl.exists()


def test_конкурентный_кэш_проб_потокобезопасен(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from mega_home.core import recorder_api
    from mega_home.core.mkv_probe import SegmentProbe

    files = []
    for i in range(20):
        f = tmp_path / f"seg_{i}.mkv"
        f.write_bytes(b"x")
        files.append(f)
    sample = SegmentProbe(True, 0.0, False, (0.0,), True)
    recorder = rec.Recorder(FakeHost(tmp_path), lambda _l: (lambda: None))
    monkeypatch.setattr(recorder_api, "parse_mkv", lambda *_a: sample)
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        try:
            for j in range(50):
                p = files[(idx + j) % len(files)]
                recorder_api.cache_probe(p, sample)
        except BaseException as err:  # noqa: BLE001
            errors.append(err)

    async def scenario() -> None:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(worker, i) for i in range(4)]
            for i in range(60):
                got = await recorder_api.probe_segment(recorder, files[i % len(files)])
                assert got.has_video is True
            for fut in futs:
                fut.result()

    asyncio.run(scenario())
    assert errors == []


def test_статистика_архива_и_фоновый_подсчёт_размеров(tmp_path: Path) -> None:
    base = rec.epoch_of("20261023T100000")
    assert base is not None
    day1_dir = tmp_path / "onvif-aa" / "2026-10-23"
    day2_dir = tmp_path / "onvif-aa" / "2026-10-24"
    (day1_dir / "preview").mkdir(parents=True)
    day2_dir.mkdir(parents=True)
    (day1_dir / "100000-10000.mkv").write_bytes(b"a" * 500)
    (day1_dir / "100010-10000.mkv").write_bytes(b"b" * 700)
    (day1_dir / "preview" / "100000-600000.mp4").write_bytes(b"p" * 200)
    (day1_dir / "activity.csv").write_bytes(b"c" * 50)
    (day2_dir / "080000-15000.mkv").write_bytes(b"d" * 900)

    camera = _camera(tmp_path)
    camera.index.load(sizes=False)
    before = camera.index.stats()
    assert before["loaded"] is True
    assert before["sized"] is False
    assert before["bytes"] is None
    assert before["segments"] == 3
    assert before["recordedS"] == 35.0
    assert before["daysCount"] == 2
    assert before["first"] == base
    assert before["last"] == rec.epoch_of("20261024T080000") + 15.0

    assert camera.index.fill_sizes() is True
    after = camera.index.stats()
    assert after["sized"] is True
    assert after["videoBytes"] == 2100
    assert after["previewBytes"] == 200
    assert after["otherBytes"] == 50
    assert after["bytes"] == 2350
    assert [d["day"] for d in after["days"]] == ["2026-10-23", "2026-10-24"]
    assert after["days"][0]["bytes"] == 1450
    assert after["days"][1]["bytes"] == 900


def test_уборка_возвращает_метрики_диска_и_срезки_в_state(tmp_path: Path) -> None:
    base = rec.epoch_of("20261023T120000")
    assert base is not None
    day_dir = tmp_path / "onvif-aa" / "2026-10-23"
    day_dir.mkdir(parents=True)
    for i in range(65):
        p = day_dir / f"{12 + i // 60:02d}{i % 60:02d}00-10000.mkv"
        p.write_bytes(b"x" * 100)
    camera = _camera(tmp_path)
    recorder = camera.rec
    recorder.limit = 1000
    recorder.local = True
    camera.index.load(sizes=True)

    res = rec.clean(tmp_path, [camera], base + 7200, limit=1000)
    assert res["total"] > 0 and res["free"] >= 0
    assert res["spaceDroppedSegments"] == 60
    assert res["spaceDroppedBytes"] == 6000
    assert res["reason"] == "limit"

    recorder._record_clean({**res, "fs": "ext4", "mount": "/dev/sda1"}, base + 7200)
    st = recorder.state()
    assert st["limit"] == 1000
    assert st["local"] is True
    assert st["disk"]["total"] == res["total"]
    assert st["disk"]["fs"] == "ext4"
    assert st["cleanup"]["reason"] == "limit"
    assert st["cleanup"]["trimmedBytes"] == 6000
    cam_st = st["cameras"]["onvif-aa"]
    assert cam_st["retainDays"] == camera.spec.retain_days
    assert cam_st["stored"]["segments"] == 5
    assert cam_st["stored"]["bytes"] == 500


def test_day_bundle_отдаёт_дни_участки_активность_и_превью_одним_запросом(tmp_path: Path) -> None:
    from mega_home.core import activity

    base = rec.epoch_of("20261023T120000")
    assert base is not None
    _segment(tmp_path, "onvif-aa", base)
    _segment(tmp_path, "onvif-aa", base + 60)
    day_dir = tmp_path / "onvif-aa" / "2026-10-23"
    (day_dir / "preview").mkdir(parents=True, exist_ok=True)
    (day_dir / "preview" / "120000-600000.mp4").write_bytes(b"p" * 100)
    activity.append(day_dir, [(int(base), 0.42)])
    recorder_damage.append(day_dir, base + 100, base + 110)
    camera = _camera(tmp_path)
    recorder = camera.rec
    (tmp_path / ".cache").mkdir(exist_ok=True)

    async def scenario() -> tuple[dict, int]:
        runner = await start_api(recorder)
        try:
            async with TestClient(TestServer(runner.app)) as client:
                bundle = await (
                    await client.get(f"/day-bundle?camera=onvif-aa&from={base}&to={base + 3600}&offset=0")
                ).json()
                foreign = (await client.get(f"/day-bundle?camera=chuzhaya&from={base}&to={base + 3600}")).status
                return bundle, foreign
        finally:
            await runner.cleanup()
            services.unregister(rec.SERVICE)

    bundle, foreign = asyncio.run(scenario())
    ms = int(base * 1000)
    assert foreign == 404
    assert bundle["days"] == ["2026-10-23"]
    assert bundle["segments"] == [[ms, ms + 10_000], [ms + 60_000, ms + 70_000]]
    assert bundle["damaged"] == [[ms + 100_000, ms + 110_000]]
    assert bundle["step"] == activity.STEP_S
    assert bundle["activity"] == [[ms, 0.42]]
    assert bundle["previews"] == [[ms, ms + 600_000]]
    assert bundle["live"] is None
    assert bundle["overview"] == []
