"""Тесты выделенного процесса `video_engine.worker` и его канала `/_bridge`."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from video_engine import host_load, recorder_api
from video_engine.worker import VideoWorker

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def test_канал_bridge_закрыт_для_бандла() -> None:
    assert recorder_api._installer_only("path", "/_bridge")  # noqa: SLF001
    assert recorder_api._installer_only("path", "/_bridge?x=1")  # noqa: SLF001
    assert recorder_api._installer_only("path", "/_bridge/extra")  # noqa: SLF001


def test_подпроцесс_worker_мост_и_чистая_остановка(tmp_path: Path) -> None:
    async def scenario() -> None:
        token = "test-video-token"
        env = {**os.environ, "MEGA_VIDEO_TOKEN": token}
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "video_engine.worker",
            "--storage",
            str(tmp_path),
            "--models",
            str(MODELS),
            cwd=str(ROOT),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdout is not None
        ready_line = await asyncio.wait_for(proc.stdout.readline(), timeout=15.0)
        ready = json.loads(ready_line.decode("utf-8"))
        assert ready["ready"] is True
        port = int(ready["port"])
        assert port > 0
        base = f"http://127.0.0.1:{port}"

        try:
            async with aiohttp.ClientSession() as session:
                # Без токена и с неверным токеном `/_bridge` отвечает 403.
                async with session.get(f"{base}/_bridge") as resp:
                    assert resp.status == 403
                async with session.get(f"{base}/_bridge", headers={"Authorization": "Bearer wrong"}) as resp:
                    assert resp.status == 403

                # `/state` доступен на петле.
                async with session.get(f"{base}/state") as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert "cameras" in body

                # Авторизованное подключение к `/_bridge`.
                async with session.ws_connect(
                    f"{base}/_bridge",
                    headers={"Authorization": f"Bearer {token}"},
                ) as ws:
                    await ws.send_json({"t": "config", "config": {"video": None}})
                    state_msg = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
                    assert state_msg["t"] == "state"
                    assert "state" in state_msg
                    assert "signals" in state_msg
                    assert "load" in state_msg
                    assert "owners" in state_msg["load"]
                    assert "spent" in state_msg["load"]

                    # Отправляем входящее событие и чистую остановку.
                    await ws.send_json({"t": "event", "frame": {"source": "test", "event": "motion", "data": {}}})
                    await ws.send_json({"t": "stop"})

            rc = await asyncio.wait_for(proc.wait(), timeout=10.0)
            assert rc == 0
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    asyncio.run(scenario())


def test_сообщения_publish_running_update_file_и_state_по_bridge(tmp_path: Path) -> None:
    async def scenario() -> None:
        worker = VideoWorker(tmp_path, token="tok")
        seen_events: list[dict[str, Any]] = []
        unsub = worker._subscribe(seen_events.append)  # noqa: SLF001
        host_load.spent("test:cpu", 1.25)
        host_load.track("test:pid", 12345)

        frame = worker._publish(  # noqa: SLF001
            "cam1",
            "motion",
            "person",
            {"person": "start"},
            local=True,
            file=("image/jpeg", b"img1"),
        )
        assert isinstance(frame, dict) and frame.get("_fid")
        worker._update_file(frame, ("image/jpeg", b"img2"))  # noqa: SLF001
        worker._running("cam1", "motion", True)  # noqa: SLF001
        state_msg = worker._state_msg()  # noqa: SLF001

        assert len(worker._outbox) == 3  # noqa: SLF001
        pub_msg, upd_msg, run_msg = list(worker._outbox)  # noqa: SLF001
        assert pub_msg["t"] == "publish"
        assert pub_msg["frame_id"] == frame["_fid"]
        assert pub_msg["file_ct"] == "image/jpeg"
        assert base64.b64decode(pub_msg["file_b64"]) == b"img1"
        assert upd_msg == {
            "t": "update_file",
            "frame_id": frame["_fid"],
            "file_ct": "image/jpeg",
            "file_b64": base64.b64encode(b"img2").decode("ascii"),
        }
        assert run_msg == {"t": "running", "access": "cam1", "source": "motion", "on": True}
        assert state_msg["t"] == "state"
        assert state_msg["load"]["owners"]["test:pid"] == 12345
        assert state_msg["load"]["spent"]["test:cpu"] == pytest.approx(1.25)
        # После drain_snapshot дельта сброшена.
        assert host_load.drain_snapshot()["spent"] == {}
        host_load.untrack("test:pid", 12345)

        await worker._handle_message({"t": "event", "frame": {"k": "v"}})  # noqa: SLF001
        assert seen_events == [{"k": "v"}]
        unsub()
        await worker.env.close()

    asyncio.run(scenario())


def test_авторизация_bridge_закрыта_по_умолчанию_без_токена(tmp_path: Path) -> None:
    async def scenario() -> None:
        class _Req:
            headers: dict[str, str] = {}

        strict = VideoWorker(tmp_path, token="")
        assert strict._authorized(_Req()) is False  # type: ignore[arg-type]  # noqa: SLF001
        await strict.env.close()

        dev = VideoWorker(tmp_path, token="", allow_no_token=True)
        assert dev._authorized(_Req()) is True  # type: ignore[arg-type]  # noqa: SLF001
        await dev.env.close()

    asyncio.run(scenario())


def test_sender_loop_не_падает_на_не_json_и_не_крутится_при_обрыве(tmp_path: Path) -> None:
    async def scenario() -> None:
        worker = VideoWorker(tmp_path, token="tok")
        worker._out_event = asyncio.Event()  # noqa: SLF001
        sent: list[dict[str, Any]] = []
        calls = 0

        class _FakeWs:
            closed = False

            async def send_json(self, msg: dict[str, Any]) -> None:
                nonlocal calls
                calls += 1
                if msg.get("bad"):
                    raise TypeError("Object of type set is not JSON serializable")
                if msg.get("fail"):
                    raise ConnectionError("broken pipe")
                sent.append(msg)

            async def close(self) -> None:
                self.closed = True

        ws = _FakeWs()
        worker._ws = ws  # type: ignore[assignment]  # noqa: SLF001
        worker._outbox.append({"bad": True})  # noqa: SLF001
        worker._outbox.append({"ok": 1})  # noqa: SLF001
        worker._outbox.append({"fail": True})  # noqa: SLF001
        worker._out_event.set()  # noqa: SLF001

        task = asyncio.create_task(worker._sender_loop())  # noqa: SLF001
        await asyncio.sleep(0.1)
        assert sent == [{"ok": 1}]
        assert calls == 3
        assert ws.closed is True
        assert worker._ws is None  # noqa: SLF001
        assert list(worker._outbox) == [{"fail": True}]  # noqa: SLF001
        worker._stopping = True  # noqa: SLF001
        worker._out_event.set()  # noqa: SLF001
        await asyncio.wait_for(task, timeout=2.0)
        await worker.env.close()

    asyncio.run(scenario())


def test_файлы_события_больше_512_кб_отбрасываются(tmp_path: Path) -> None:
    async def scenario() -> None:
        worker = VideoWorker(tmp_path, token="tok")
        big = ("image/jpeg", b"x" * (512 * 1024 + 1))
        frame = worker._publish("cam1", "motion", "person", {}, file=big)  # noqa: SLF001
        pub = worker._outbox.popleft()  # noqa: SLF001
        assert pub["file_b64"] is None and pub["file_ct"] is None
        worker._update_file(frame, big)  # noqa: SLF001
        assert len(worker._outbox) == 0  # noqa: SLF001
        await worker.env.close()

    asyncio.run(scenario())


def test_person_load_возвращает_none_если_файл_модели_отсутствует(tmp_path: Path) -> None:
    from video_engine import person

    assert person.load(None, path=tmp_path / "missing_model.npz") is None
