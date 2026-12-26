"""Тесты хранилища пакетов (`PackageStore`) и моста видеодвижка (`VideoBridge`)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import shutil
import time
from pathlib import Path
from typing import Any

import aiohttp

from mega_home.core import host_load, services
from mega_home.core.api import ManagerError
from mega_home.core.host import PlainHost
from mega_home.core.package_store import PackageStore
from mega_home.core.video_bridge import ROLLBACK_WHY, WAIT_WHY, VideoBridge, _installer_only

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_VIDEO_ENGINE = REPO_ROOT / "video_engine"
REAL_MODELS = REPO_ROOT / "models"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest(version: str, files: dict[str, bytes]) -> dict[str, Any]:
    return {
        "version": version,
        "files": [
            {"path": rel, "sha256": _sha256(body), "bytes": len(body)}
            for rel, body in sorted(files.items())
        ],
    }


async def _wait_until(predicate: Any, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("условие не выполнилось за отведённое время")


def _stage_dir(dest: Path, marker: str, files: dict[str, bytes], mtime: float | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for rel, body in files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    assert (dest / marker).is_file()
    if mtime is not None:
        os.utime(dest, (mtime, mtime))


def _fake_worker_source(tag: str) -> bytes:
    return f"""
import asyncio, base64, json, os, sys
from aiohttp import web

async def main():
    token = os.environ.get("MEGA_VIDEO_TOKEN", "")
    stop = asyncio.Event()
    app = web.Application()
    async def state(_req):
        return web.json_response({{"enabled": False, "tag": "{tag}", "pid": os.getpid()}})
    async def bridge(req):
        if token and req.headers.get("Authorization") != f"Bearer {{token}}":
            return web.Response(status=403)
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        await ws.send_json({{
            "t": "state",
            "state": {{"enabled": False, "tag": "{tag}", "pid": os.getpid()}},
            "signals": {{"cam1": {{"person": True}}}},
            "load": {{"owners": {{"record:cam1": os.getpid()}}, "spent": {{"motion:cam1": 0.25}}}},
        }})
        await ws.send_json({{
            "t": "running", "access": "video", "source": "cam1", "on": True,
        }})
        await ws.send_json({{
            "t": "publish", "access": "video", "source": "cam1", "event": "person",
            "data": {{"tag": "{tag}"}}, "local": True, "frame_id": "f1",
            "file_ct": "image/jpeg", "file_b64": base64.b64encode(b"img1").decode(),
        }})
        await ws.send_json({{
            "t": "update_file", "frame_id": "f1",
            "file_ct": "image/jpeg", "file_b64": base64.b64encode(b"img2").decode(),
        }})
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if data.get("t") == "stop":
                    stop.set()
                    break
        await ws.close()
        return ws
    app.router.add_get("/state", state)
    app.router.add_get("/_bridge", bridge)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = int(runner.addresses[0][1])
    sys.stdout.write(json.dumps({{"ready": True, "port": port}}) + "\\n")
    sys.stdout.flush()
    await stop.wait()
    await runner.cleanup()

asyncio.run(main())
""".encode("utf-8")


def test_package_store_инкрементальная_докачка_подмена_и_откат(tmp_path: Path) -> None:
    env = PlainHost(tmp_path)
    fetched: list[str] = []
    swaps: list[str | None] = []
    current_version = "v1"
    files_by_version = {
        "v1": {
            "video_engine/worker.py": b"print('v1')",
            "video_engine/shared.bin": b"SAME-CONTENT",
        },
        "v2": {
            "video_engine/worker.py": b"print('v2')",
            "video_engine/shared.bin": b"SAME-CONTENT",
        },
    }
    unavailable = False

    async def fetch_manifest() -> dict[str, Any]:
        if unavailable:
            raise ManagerError("HTTP 404")
        return _manifest(current_version, files_by_version[current_version])

    async def fetch_file(path: str) -> bytes:
        fetched.append(path)
        return files_by_version[current_version][path]

    store = PackageStore(
        env,
        fetch_manifest,
        fetch_file,
        dirname="mega_home_video",
        marker="video_engine/worker.py",
        max_files=10,
        max_total_bytes=1024 * 1024,
    )
    store.on_swap = lambda: swaps.append(store.version)

    async def run() -> None:
        assert await store.async_sync() is True
        assert store.version == "v1"
        assert store.active_dir is not None and (store.active_dir / "video_engine/worker.py").read_bytes() == b"print('v1')"
        assert sorted(fetched) == ["video_engine/shared.bin", "video_engine/worker.py"]
        assert swaps == ["v1"]

        # Повтор той же версии не качает файлы заново.
        fetched.clear()
        assert await store.async_sync() is False
        assert fetched == []

        # Обновление на v2 переиспользует неизменившийся shared.bin.
        current_version_box["v"] = "v2"
        os.utime(store.active_dir, (time.time() - 10, time.time() - 10))
        assert await store.async_sync() is True
        assert store.version == "v2"
        assert fetched == ["video_engine/worker.py"]
        assert swaps == ["v1", "v2"]

        # Откат возвращает v1 и не даёт снова скачать сбойную v2.
        assert store.rollback("упал при старте") is True
        assert store.version == "v1"
        assert store.last_error == "упал при старте"
        fetched.clear()
        assert await store.async_sync() is False
        assert fetched == []
        assert store.version == "v1"

        # Недоступность манифеста (404) фиксируется без исключения.
        unavailable_box["on"] = True
        current_version_box["v"] = "v3"
        assert await store.async_sync() is False
        assert store.last_error and "404" in store.last_error

    current_version_box = {"v": "v1"}
    unavailable_box = {"on": False}

    async def fetch_manifest_boxed() -> dict[str, Any]:
        nonlocal current_version, unavailable
        current_version = current_version_box["v"]
        unavailable = unavailable_box["on"]
        return await fetch_manifest()

    store._fetch_manifest = fetch_manifest_boxed  # noqa: SLF001
    asyncio.run(run())


def test_video_bridge_ожидает_загрузки_пакета_и_блокирует_инсталляторские_пути(tmp_path: Path) -> None:
    env = PlainHost(tmp_path)
    async def no_manifest() -> dict[str, Any]:
        raise ManagerError("HTTP 404")
    async def no_file(_path: str) -> bytes:
        raise ManagerError("HTTP 404")
    video_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_video", marker="video_engine/worker.py", max_files=10, max_total_bytes=1024,
    )
    models_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_models", marker="models.json", max_files=10, max_total_bytes=1024,
    )
    bridge = VideoBridge(env, video_store, models_store, lambda _cb: lambda: None)

    assert bridge.state()["why"] == WAIT_WHY
    assert bridge.live_signals() == {}
    for blocked in (
        "/_bridge", "/_bridge/ws", "/state", "/disks", "/folders", "/mount",
        "/probe", "/probe/rtsp", "/face-embed", "/face-sightings", "/face-sightings/1.jpg",
        "/custom-obj-embed", "/custom-obj-test", "/sessions/abc.ts",
    ):
        assert _installer_only("path", blocked) is not None, blocked
    assert _installer_only("path", "/days") is None
    assert _installer_only("path", "/segments") is None


def test_video_bridge_запускает_реальный_worker_с_моделями_и_горячо_перезагружает(tmp_path: Path) -> None:
    env = PlainHost(tmp_path / "storage")
    video_root = env.cache_path("mega_home_video")
    staged_video = video_root / "v-real"
    shutil.copytree(REAL_VIDEO_ENGINE, staged_video / "video_engine", ignore=shutil.ignore_patterns("__pycache__"))
    models_root = env.cache_path("mega_home_models")
    staged_models = models_root / "m-real"
    shutil.copytree(REAL_MODELS, staged_models)

    async def no_manifest() -> dict[str, Any]:
        raise ManagerError("unused")
    async def no_file(_path: str) -> bytes:
        raise ManagerError("unused")
    video_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_video", marker="video_engine/worker.py", max_files=200, max_total_bytes=16 * 1024 * 1024,
    )
    models_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_models", marker="models.json", max_files=40, max_total_bytes=64 * 1024 * 1024,
    )

    async def run() -> None:
        await video_store.async_load()
        await models_store.async_load()
        assert video_store.active_dir == staged_video
        assert models_store.active_dir == staged_models

        bridge = VideoBridge(env, video_store, models_store, lambda _cb: lambda: None)
        try:
            bridge.apply({"video": None})
            await _wait_until(lambda: services.resolve("recorder") is not None and "cameras" in bridge.state(), timeout=20.0)
            port1 = services.resolve("recorder")
            assert port1 is not None and port1 > 0
            assert host_load._owners.get("video_worker") is not None  # noqa: SLF001
            assert bridge.state()["enabled"] is False
            assert services.entry("recorder") is not None
            assert services.entry("recorder").bundle_guard is not None  # type: ignore[union-attr]
            assert services.entry("recorder").bundle_guard("path", "/_bridge") is not None  # type: ignore[union-attr]

            bridge.apply({"video": {"cameras": []}})
            await _wait_until(lambda: bridge.state().get("enabled") is True, timeout=10.0)

            async with aiohttp.ClientSession() as session:
                async with session.get(f"http://127.0.0.1:{port1}/state") as resp:
                    assert resp.status == 200
                    data = await resp.json()
                    assert "cameras" in data and data["enabled"] is True

            # Горячая перезагрузка меняет только процесс воркера (новый PID).
            old_pid = host_load._owners.get("video_worker")  # noqa: SLF001
            bridge.reload_engine()
            await _wait_until(
                lambda: host_load._owners.get("video_worker") not in (None, old_pid) and services.resolve("recorder") is not None,  # noqa: SLF001
                timeout=20.0,
            )
            port2 = services.resolve("recorder")
            assert port2 is not None and port2 > 0
            async with aiohttp.ClientSession() as session:
                async with session.get(f"http://127.0.0.1:{port2}/state") as resp:
                    assert resp.status == 200
        finally:
            await bridge.async_stop()
            await env.close()

        assert services.resolve("recorder") is None
        assert "video_worker" not in host_load._owners  # noqa: SLF001

    asyncio.run(run())


def test_video_bridge_пробрасывает_события_файлы_и_нагрузку_воркера(tmp_path: Path) -> None:
    env = PlainHost(tmp_path / "storage")
    _stage_dir(
        env.cache_path("mega_home_video") / "v1",
        "video_engine/worker.py",
        {
            "video_engine/__init__.py": b"",
            "video_engine/worker.py": _fake_worker_source("ok-v1"),
        },
    )

    async def no_manifest() -> dict[str, Any]:
        raise ManagerError("unused")
    async def no_file(_path: str) -> bytes:
        raise ManagerError("unused")
    video_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_video", marker="video_engine/worker.py", max_files=20, max_total_bytes=1024 * 1024,
    )
    models_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_models", marker="models.json", max_files=20, max_total_bytes=1024 * 1024,
    )

    published: list[tuple[Any, ...]] = []
    updated: list[tuple[Any, tuple[str, bytes]]] = []
    running_calls: list[tuple[str, str, bool]] = []
    host_load._inside.clear()  # noqa: SLF001

    def on_publish(access: str, source: str, event: str, data: Any, *, local: bool = False, file: Any = None) -> dict[str, Any]:
        frame = {"id": "host-f1", "access": access, "source": source, "event": event, "data": data, "local": local, "file": file}
        published.append((access, source, event, data, local, file))
        return frame

    async def run() -> None:
        await video_store.async_load()
        bridge = VideoBridge(
            env,
            video_store,
            models_store,
            lambda _cb: lambda: None,
            publish=on_publish,
            running=lambda a, s, on: running_calls.append((a, s, on)),
            update_file=lambda frame, file_tuple: updated.append((frame, file_tuple)),
        )
        try:
            bridge.apply({"video": {"enabled": False}})
            await _wait_until(
                lambda: len(published) == 1 and len(updated) == 1 and len(running_calls) == 1 and bridge.live_signals(),
                timeout=10.0,
            )
            assert published[0][:5] == ("video", "cam1", "person", {"tag": "ok-v1"}, True)
            assert published[0][5] == ("image/jpeg", b"img1")
            assert updated[0][0]["id"] == "host-f1"
            assert updated[0][1] == ("image/jpeg", b"img2")
            assert running_calls == [("video", "cam1", True)]
            assert bridge.live_signals() == {"cam1": {"person": True}}
            assert "record:cam1" in host_load._owners  # noqa: SLF001
            assert host_load._inside.get("motion:cam1", 0.0) >= 0.25  # noqa: SLF001
        finally:
            await bridge.async_stop()
            await env.close()
        assert "record:cam1" not in host_load._owners  # noqa: SLF001

    asyncio.run(run())


def test_video_bridge_автоматически_откатывает_падающую_версию_на_прежнюю(tmp_path: Path) -> None:
    env = PlainHost(tmp_path / "storage")
    now = time.time()
    _stage_dir(
        env.cache_path("mega_home_video") / "v1-good",
        "video_engine/worker.py",
        {
            "video_engine/__init__.py": b"",
            "video_engine/worker.py": _fake_worker_source("good-v1"),
        },
        mtime=now - 10,
    )
    _stage_dir(
        env.cache_path("mega_home_video") / "v2-broken",
        "video_engine/worker.py",
        {
            "video_engine/__init__.py": b"",
            "video_engine/worker.py": b"import sys; sys.exit(1)\n",
        },
        mtime=now,
    )

    async def no_manifest() -> dict[str, Any]:
        raise ManagerError("unused")
    async def no_file(_path: str) -> bytes:
        raise ManagerError("unused")
    video_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_video", marker="video_engine/worker.py", max_files=20, max_total_bytes=1024 * 1024,
    )
    models_store = PackageStore(
        env, no_manifest, no_file,
        dirname="mega_home_models", marker="models.json", max_files=20, max_total_bytes=1024 * 1024,
    )
    status_changes: list[str | None] = []

    async def run() -> None:
        await video_store.async_load()
        assert video_store.version == "v2-broken"
        bridge = VideoBridge(
            env,
            video_store,
            models_store,
            lambda _cb: lambda: None,
            crash_window_s=15.0,
            on_status_change=lambda: status_changes.append(video_store.version),
        )
        try:
            bridge.apply({"video": {"enabled": False}})
            await _wait_until(
                lambda: video_store.version == "v1-good" and bridge.state().get("tag") == "good-v1",
                timeout=15.0,
            )
            assert video_store.last_error == ROLLBACK_WHY
            assert status_changes == ["v1-good"]
            port = services.resolve("recorder")
            assert port is not None and port > 0
            async with aiohttp.ClientSession() as session:
                async with session.get(f"http://127.0.0.1:{port}/state") as resp:
                    assert resp.status == 200
                    assert (await resp.json())["tag"] == "good-v1"
        finally:
            await bridge.async_stop()
            await env.close()

    asyncio.run(run())
