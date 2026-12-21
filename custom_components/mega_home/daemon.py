"""Точка входа автономной службы Mega Home (без Home Assistant)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
import types
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


def _bootstrap_package() -> None:
    """Зарегистрировать пакет `mega_home` без исполнения `__init__.py` (где импортируется `homeassistant`).

    ⚠ Убираем каталог пакета из `sys.path`: иначе при запуске скрипта внутри него
    `http.py` перекрывает стандартный модуль `http` для `aiohttp`.
    """
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != PACKAGE_DIR]
    if "mega_home" in sys.modules:
        return
    pkg = types.ModuleType("mega_home")
    pkg.__path__ = [str(PACKAGE_DIR)]
    pkg.__package__ = "mega_home"
    sys.modules["mega_home"] = pkg


_bootstrap_package()

from mega_home.setup_key import parse_key  # noqa: E402
from mega_home.standalone.runtime import DEFAULT_PORT, StandaloneCoordinator  # noqa: E402

DAEMON_LOG = logging.getLogger("mega_home_daemon")


@dataclass(frozen=True)
class DaemonConfig:
    manager_url: str
    token: str
    port: int
    verify_ssl: bool
    storage_dir: Path
    # Без веб-интерфейса: служба — только шлюз (MQTT-экспорт и канал к менеджеру), порт не слушает.
    web: bool = True


def load_config(path: Path) -> DaemonConfig:
    """Прочитать конфигурацию службы из JSON-файла."""
    raw = json.loads(path.read_text("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Конфигурация должна быть JSON-объектом")
    key = raw.get("key")
    if isinstance(key, str) and key.strip():
        parsed = parse_key(key)
        if parsed is None:
            raise ValueError("Поле key должно быть вида <адрес>#<токен>")
        manager_url, token = parsed
    else:
        manager_url = str(raw.get("manager_url") or "").strip().rstrip("/")
        token = str(raw.get("token") or "").strip()
    if not manager_url or not token:
        raise ValueError("В конфигурации не указаны manager_url и token (или key)")
    port_raw = raw.get("port", DEFAULT_PORT)
    if isinstance(port_raw, bool) or not isinstance(port_raw, int) or not 1 <= port_raw <= 65535:
        raise ValueError("Некорректный номер порта")
    verify_ssl = raw.get("verify_ssl", True)
    if not isinstance(verify_ssl, bool):
        raise ValueError("Поле verify_ssl должно быть логическим значением")
    web = raw.get("web", True)
    if not isinstance(web, bool):
        raise ValueError("Поле web должно быть логическим значением")
    storage_raw = raw.get("storage_dir")
    storage_dir = Path(storage_raw) if isinstance(storage_raw, str) and storage_raw.strip() else path.parent / "storage"
    return DaemonConfig(
        manager_url=manager_url,
        token=token,
        port=port_raw,
        verify_ssl=verify_ssl,
        storage_dir=storage_dir,
        web=web,
    )


async def _run(config: DaemonConfig, *, check_only: bool = False) -> None:
    if check_only:
        _import_all_runtime_modules()
    coordinator = StandaloneCoordinator(
        config.storage_dir,
        config.manager_url,
        config.token,
        port=config.port,
        verify_ssl=config.verify_ssl,
        with_web=config.web,
        package_dir=PACKAGE_DIR,
    )
    if check_only:
        coordinator.init_subsystems()
        await coordinator.env.close()
        return

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await coordinator.async_start()
    if config.web:
        DAEMON_LOG.info("Mega Home запущен на порту %d (хранилище %s)", coordinator.bound_port, config.storage_dir)
    else:
        DAEMON_LOG.info("Mega Home запущен без веб-интерфейса (хранилище %s)", config.storage_dir)
    try:
        await stop_event.wait()
    finally:
        DAEMON_LOG.info("Остановка Mega Home")
        await coordinator.async_stop()


def _import_all_runtime_modules() -> None:
    """Импортировать модули службы без HA, чтобы `--check` ловил отложенные импорты на контроллере."""
    import importlib

    modules = ["mega_home.link", "mega_home.host_system", "mega_home.setup_key", "mega_home.wb_local"]
    for sub in ("core", "standalone"):
        modules.append(f"mega_home.{sub}")
        for path in sorted((PACKAGE_DIR / sub).glob("*.py")):
            if path.stem != "__init__":
                modules.append(f"mega_home.{sub}.{path.stem}")
    for name in modules:
        importlib.import_module(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Автономная служба Mega Home")
    parser.add_argument("--config", required=True, help="Путь к JSON-файлу конфигурации")
    parser.add_argument("--check", action="store_true", help="Проверить конфигурацию и сборку модулей без запуска")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(Path(args.config).resolve())
    asyncio.run(_run(config, check_only=args.check))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
