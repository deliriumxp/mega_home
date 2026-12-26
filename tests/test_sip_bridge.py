"""SIP-мост домофонии: включение по конфигу и диалплан файлами менеджера.

⚠ Настоящий Asterisk здесь не запускается — его проверяет стенд. Спека держит
то, что ломается молча: мост не поднимается без флага и без диалплана,
пароль ARI дом генерирует и подставляет сам, инфраструктурные файлы — данные
процесса, не диалплана (`docs/plan-thin-gateway.md`, пункт 4).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from mega_home.core import sip_bridge as sb
from mega_home.core.assets import AssetStore

from fake_host import FakeHost

ARI_TEMPLATE = "[general]\nenabled = yes\n\n[mega_home]\npassword = {ari_password}\n"
PJSIP = "[global]\ntype=global\n"
EXTENSIONS = "[from-panel]\nexten => _X.,1,NoOp()\n"

DIALPLAN_CONFIG = {
    "intercom": {"sipBridge": True},
    "assets": {
        "asterisk/pjsip.conf": {"v": "1"},
        "asterisk/extensions.conf": {"v": "1"},
        "asterisk/ari.conf": {"v": "1"},
    },
}


def _store_with_dialplan(tmp_path: Path) -> AssetStore:
    store = AssetStore(tmp_path)
    store.save("asterisk/pjsip.conf", "1", PJSIP.encode())
    store.save("asterisk/extensions.conf", "1", EXTENSIONS.encode())
    store.save("asterisk/ari.conf", "1", ARI_TEMPLATE.encode())
    return store


def test_без_флага_мост_не_поднимается(tmp_path: Path) -> None:
    host = FakeHost()
    bridge = sb.SipBridge(host, AssetStore(tmp_path))
    bridge.apply({"version": "x"})
    bridge.apply({"intercom": {"sipBridge": "yes"}})
    assert host.spawned == []
    assert bridge.state()["why"] == "выключен в конфиге объекта"


def test_флаг_запускает_фоновую_задачу_один_раз(tmp_path: Path) -> None:
    host = FakeHost()
    bridge = sb.SipBridge(host, AssetStore(tmp_path))
    bridge.apply(DIALPLAN_CONFIG)
    # Конфиг посреди установки пакетов не должен запускать вторую.
    bridge.apply(DIALPLAN_CONFIG)
    assert host.spawned == ["mega_home sip bridge"]
    assert bridge.state()["enabled"] is True


def test_нет_ни_asterisk_ни_apk(monkeypatch, tmp_path: Path) -> None:  # noqa: ANN001
    monkeypatch.setattr(sb.shutil, "which", lambda _name: None)
    bridge = sb.SipBridge(FakeHost(), AssetStore(tmp_path))
    assert asyncio.run(bridge._async_binary()) is None
    assert "поставить нечем" in bridge.state()["why"]


def test_без_диалплана_от_менеджера_мост_не_пишет_конфиг(tmp_path: Path) -> None:
    host = FakeHost()
    bridge = sb.SipBridge(host, AssetStore(tmp_path))
    bridge._dialplan_versions = sb._dialplan_versions(DIALPLAN_CONFIG)
    assert asyncio.run(bridge._async_write()) is False
    assert "не пришёл файлами" in bridge._why


def test_диалплан_пишется_как_есть_кроме_подстановки_пароля_ari(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    store = _store_with_dialplan(assets_dir)
    root = tmp_path / "sip"
    host = FakeHost(root=tmp_path)
    bridge = sb.SipBridge(host, store)
    bridge._root = root
    bridge._dialplan_versions = sb._dialplan_versions(DIALPLAN_CONFIG)

    assert asyncio.run(bridge._async_write()) is True

    pjsip = (root / "etc" / "pjsip.conf").read_text()
    extensions = (root / "etc" / "extensions.conf").read_text()
    ari = (root / "etc" / "ari.conf").read_text()
    assert pjsip == PJSIP
    assert extensions == EXTENSIONS
    # ⚠ Единственная подстановка дома: пароль ARI дом сгенерировал сам.
    assert "{ari_password}" not in ari
    assert bridge._keys["ari"] in ari
    assert len(bridge._keys["ari"]) >= 16


def test_инфраструктурные_файлы_не_диалплан(tmp_path: Path) -> None:
    files = sb._infra_config(tmp_path)
    assert set(files) == {
        "asterisk.conf", "modules.conf", "logger.conf", "cdr.conf", "cel.conf", "http.conf", "rtp.conf"
    }
    assert f"astetcdir => {tmp_path}/etc" in files["asterisk.conf"]
    assert f"bindport={sb.HTTP_PORT}" in files["http.conf"]
    assert "bindaddr=127.0.0.1" in files["http.conf"]
    assert f"rtpstart={sb.RTP_START}" in files["rtp.conf"]


def test_мост_не_пишет_файлов_логов_и_сносит_старые(tmp_path: Path) -> None:
    files = sb._infra_config(tmp_path)
    # Только консоль: файловый канал рос без ротации, CDR писал Master.csv на каждый вызов.
    channels = files["logger.conf"].split("[logfiles]", 1)[1].split()
    assert channels[0] == "console" and "messages" not in files["logger.conf"]
    assert "queue_log = no" in files["logger.conf"]
    assert "enable = no" in files["cdr.conf"] and "enable = no" in files["cel.conf"]
    old = tmp_path / "log" / "cdr-csv"
    old.mkdir(parents=True)
    (old / "Master.csv").write_text("x")
    sb._write_all(tmp_path, {"ari": "p" * 16}, {})
    assert list((tmp_path / "log").iterdir()) == []


def test_смена_версии_диалплана_у_работающего_моста_перечитывает_конфиг(tmp_path: Path) -> None:
    host = FakeHost()
    bridge = sb.SipBridge(host, AssetStore(tmp_path))
    bridge._ready, bridge._written = True, {"asterisk/pjsip.conf": "1"}
    bridge.apply(DIALPLAN_CONFIG)
    assert host.spawned == ["mega_home sip bridge"]


def test_reconcile_дочитывает_отключение_пришедшее_во_время_старта(tmp_path: Path) -> None:
    store = _store_with_dialplan(tmp_path / "assets")
    host = FakeHost(root=tmp_path)
    bridge = sb.SipBridge(host, store)
    bridge._wanted = True
    bridge._dialplan_versions = sb._dialplan_versions(DIALPLAN_CONFIG)
    stopped = []

    async def fake_start(versions=None):  # noqa: ANN001
        bridge._ready = True
        bridge._written = dict(versions or {})
        # Посреди старта пришёл конфиг с выключением моста.
        bridge._wanted = False

    async def fake_stop():
        bridge._ready = False
        stopped.append(True)

    bridge._async_start = fake_start  # type: ignore[method-assign]
    bridge._async_stop = fake_stop  # type: ignore[method-assign]
    asyncio.run(bridge._async_reconcile())
    assert stopped == [True]
    assert bridge.is_running() is False


def test_неудачный_core_reload_не_затирает_версию_для_повтора(tmp_path: Path) -> None:
    store = _store_with_dialplan(tmp_path / "assets")
    host = FakeHost(root=tmp_path)
    bridge = sb.SipBridge(host, store)
    bridge._root = tmp_path / "sip"
    bridge._wanted = True
    bridge._ready = True
    bridge._written = {"asterisk/pjsip.conf": "0", "asterisk/extensions.conf": "0", "asterisk/ari.conf": "0"}
    bridge._dialplan_versions = sb._dialplan_versions(DIALPLAN_CONFIG)

    async def fail_ctl(_cmd: str):
        return None

    bridge._async_ctl = fail_ctl  # type: ignore[method-assign]
    asyncio.run(bridge._async_reconcile())
    assert bridge._written["asterisk/pjsip.conf"] == "0"


def test_падение_asterisk_снимает_вызовы_и_планирует_перезапуск(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    host = FakeHost(root=tmp_path)
    bridge = sb.SipBridge(host, AssetStore(tmp_path))
    proc = MagicMock()
    proc.returncode = 137
    bridge._proc = proc
    bridge._ready = True
    bridge._wanted = True
    bridge.calls = MagicMock()
    bridge.calls.stop = AsyncMock()

    asyncio.run(bridge._on_proc_exit(proc))
    assert bridge.is_running() is False
    assert "137" in bridge.state()["why"]
    bridge.calls.stop.assert_awaited_once()
    assert "mega_home sip restart" in host.spawned


def test_modules_conf_использует_явный_список_и_фильтрует_отсутствующие(tmp_path: Path) -> None:
    full = sb._modules_conf(tmp_path / "nonexistent")
    assert "autoload = no" in full
    assert "load => chan_pjsip.so" in full
    assert "load => res_ari_bridges.so" in full
    assert "load => res_websocket_client.so" in full

    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    (mod_dir / "chan_pjsip.so").write_bytes(b"")
    (mod_dir / "res_ari.so").write_bytes(b"")
    filtered = sb._modules_conf(mod_dir)
    assert "load => chan_pjsip.so" in filtered
    assert "load => res_ari.so" in filtered
    assert "res_websocket_client.so" not in filtered


def test_смена_modules_conf_перезапускает_усыновлённый_asterisk(tmp_path: Path) -> None:
    store = _store_with_dialplan(tmp_path / "assets")
    host = FakeHost(root=tmp_path)
    bridge = sb.SipBridge(host, store)
    bridge._root = tmp_path / "sip"
    (bridge._root / "etc").mkdir(parents=True)
    (bridge._root / "etc" / "modules.conf").write_text("[modules]\nautoload = yes\n", encoding="utf-8")
    bridge._dialplan_versions = sb._dialplan_versions(DIALPLAN_CONFIG)

    ctl_cmds: list[str] = []
    running = [True]

    async def fake_binary():
        return "/usr/sbin/asterisk"

    async def fake_ctl(cmd: str):
        ctl_cmds.append(cmd)
        if cmd == "core stop gracefully":
            running[0] = False
            return ""
        return "uptime" if running[0] else None

    bridge._async_binary = fake_binary  # type: ignore[method-assign]
    bridge._async_ctl = fake_ctl  # type: ignore[method-assign]
    # После остановки старого процесса `_port_busy` вернёт порт, чтобы тест не запускал настоящий бинарник.
    orig_busy = sb._port_busy
    sb._port_busy = lambda: 5060  # type: ignore[assignment]
    try:
        asyncio.run(bridge._async_start())
    finally:
        sb._port_busy = orig_busy  # type: ignore[assignment]
    assert "core stop gracefully" in ctl_cmds
    assert "core reload" not in ctl_cmds


def test_watch_adopted_проверяет_живучесть_через_ari_без_подпроцесса(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock, MagicMock

    host = FakeHost(root=tmp_path)
    bridge = sb.SipBridge(host, AssetStore(tmp_path))
    bridge._ready = bridge._adopted = True
    bridge._adopted_pid = None
    ctl_calls: list[str] = []

    async def fake_ctl(cmd: str):
        ctl_calls.append(cmd)
        return "uptime"

    bridge._async_ctl = fake_ctl  # type: ignore[method-assign]
    bridge.calls = MagicMock()
    bridge.calls.alive = AsyncMock(return_value=True)
    assert asyncio.run(bridge._adopted_alive()) is True
    assert ctl_calls == []
    # Если ARI недоступен, проверяем fallback на asterisk -rx.
    bridge.calls.alive = AsyncMock(return_value=False)
    assert asyncio.run(bridge._adopted_alive()) is True
    assert ctl_calls == ["core show uptime"]
    # Если PID точно отсутствует в /proc, считаем процесс мёртвым без запуска подпроцесса.
    ctl_calls.clear()
    bridge._adopted_pid = 999999999
    assert asyncio.run(bridge._adopted_alive()) is False
    assert ctl_calls == []
    # Если PID переиспользован не-Asterisk процессом (наш pytest), считаем Asterisk мёртвым без asterisk -rx.
    import os
    bridge._adopted_pid = os.getpid()
    assert asyncio.run(bridge._adopted_alive()) is False
    assert ctl_calls == []
