"""SIP-мост домофонии: свой Asterisk рядом с Home Assistant — схема своего go2rtc.

Диалплан (`pjsip.conf`, `extensions.conf`, `ari.conf`) приходит файлами менеджера (`assets.py`),
дом подставляет только свой пароль ARI (`{ari_password}`) и ведёт жизненный цикл процесса.
"""

from __future__ import annotations

import asyncio, json, os, secrets, shutil, socket
from collections import deque
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import Any

from . import host_load, services
from .assets import AssetStore
from .const import LOGGER
from .host import Host
from .sip_calls import DoorCalls, _bound

SIP_PORT, HTTP_PORT, RTP_START, RTP_END = 5060, 8188, 20000, 20200
STUN, LOOPBACK, STORE_DIR = "stun.home-assistant.io:3478", "127.0.0.1", "mega_home_sip"
DIALPLAN_KEYS = ("asterisk/pjsip.conf", "asterisk/extensions.conf", "asterisk/ari.conf")
_DIALPLAN_FILES = {key: key.rsplit("/", 1)[1] for key in DIALPLAN_KEYS}
PACKAGES = ("asterisk", "asterisk-srtp")
INSTALL_TIMEOUT, READY_TIMEOUT, LOG_TAIL = 300.0, 30.0, 40
RESTART_MIN_S, RESTART_MAX_S, HEALTHY_UPTIME_S = 2.0, 60.0, 30.0
MODULES_DIR = Path("/usr/lib/asterisk/modules")
# Явный список модулей Asterisk вместо `autoload = yes` (316 модулей → ~51): экономит ~23 МБ ОЗУ и ~16 потоков.
_LOAD = (
    "res_timing_timerfd.so", "res_crypto.so", "res_srtp.so", "res_sorcery_config.so", "res_sorcery_memory.so", "res_sorcery_astdb.so",
    "res_http_websocket.so", "res_websocket_client.so", "res_stasis.so", "res_stasis_answer.so", "res_stasis_playback.so",
    "res_stasis_recording.so", "res_stasis_snoop.so", "res_ari.so", "res_ari_model.so", "res_ari_applications.so",
    "res_ari_asterisk.so", "res_ari_bridges.so", "res_ari_channels.so", "res_ari_events.so", "res_pjproject.so", "res_pjsip.so",
    "res_pjsip_pubsub.so", "res_pjsip_session.so", "res_pjsip_sdp_rtp.so", "res_pjsip_transport_websocket.so",
    "res_pjsip_endpoint_identifier_ip.so", "res_pjsip_endpoint_identifier_user.so", "res_pjsip_authenticator_digest.so",
    "res_pjsip_outbound_authenticator_digest.so", "res_pjsip_outbound_registration.so", "res_pjsip_caller_id.so",
    "res_pjsip_nat.so", "res_pjsip_header_funcs.so", "res_pjsip_dtmf_info.so", "res_pjsip_rfc3326.so", "chan_pjsip.so",
    "res_rtp_asterisk.so", "bridge_simple.so", "bridge_native_rtp.so", "bridge_softmix.so", "bridge_builtin_features.so",
    "pbx_config.so", "app_stasis.so", "app_dial.so", "app_echo.so", "func_callerid.so", "func_channel.so", "func_strings.so",
    "codec_ulaw.so", "codec_alaw.so", "codec_a_mu.so", "codec_g722.so", "codec_resample.so",
)


def _modules_conf(mod_dir: Path = MODULES_DIR) -> str:
    has_dir = mod_dir.is_dir()
    mods = [m for m in _LOAD if not has_dir or (mod_dir / m).is_file()]
    return "[modules]\nautoload = no\n" + "".join(f"load => {m}\n" for m in mods)


def _dialplan_versions(config: dict[str, Any] | None) -> dict[str, str]:
    raw = (config or {}).get("assets") or {}
    return {k: e["v"] for k in DIALPLAN_KEYS if isinstance((e := raw.get(k)), dict) and isinstance(e.get("v"), str) and e["v"]}


def _atomic_write(path: Path, text: str, mode: int | None = None) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    if mode is not None:
        tmp.chmod(mode)
    os.replace(tmp, path)


def load_secrets(root: Path) -> dict[str, str]:
    """Пароль ARI: генерируется один раз и хранится в каталоге моста (нужен для усыновления)."""
    path = root / "secrets.json"
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    if not isinstance(stored.get("ari"), str) or len(stored["ari"]) < 16:
        stored["ari"] = secrets.token_urlsafe(18)
        root.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, json.dumps(stored), mode=0o600)
    return stored


def _infra_config(root: Path, *, rtp_start: int = RTP_START, rtp_end: int = RTP_END, stun: str = STUN) -> dict[str, str]:
    """Инфраструктурные файлы процесса Asterisk (не диалплан)."""
    return {
        "asterisk.conf": (
            f"[directories]\nastcachedir => {root}/cache\nastetcdir => {root}/etc\n"
            f"astmoddir => /usr/lib/asterisk/modules\nastvarlibdir => {root}/lib\nastdbdir => {root}/lib\n"
            f"astkeydir => {root}/lib\nastdatadir => /usr/share/asterisk\nastagidir => {root}/agi-bin\n"
            f"astspooldir => {root}/spool\nastrundir => {root}/run\nastlogdir => {root}/log\n"
            f"astsbindir => /usr/sbin\n\n[options]\nverbose = 3\n"
        ),
        "modules.conf": _modules_conf(),
        # Только консоль: файловый лог рос без ротации; queue_log/CDR/CEL гасим явно.
        "logger.conf": "[general]\nqueue_log = no\n[logfiles]\nconsole => notice,warning,error,verbose\n",
        "cdr.conf": "[general]\nenable = no\n",
        "cel.conf": "[general]\nenable = no\n",
        "http.conf": f"[general]\nservername=mega_home\nenabled=yes\nbindaddr={LOOPBACK}\nbindport={HTTP_PORT}\n",
        "rtp.conf": f"[general]\nrtpstart={rtp_start}\nrtpend={rtp_end}\nicesupport=yes\nstunaddr={stun}\n",
    }


def _write_dialplan(root: Path, files: dict[str, bytes], ari_password: str) -> None:
    for key, raw in files.items():
        name, text = _DIALPLAN_FILES[key], raw.decode("utf-8")
        if name == "ari.conf":
            text = text.replace("{ari_password}", ari_password)
        _atomic_write(root / "etc" / name, text)


def _write_all(root: Path, keys: dict[str, str], dialplan: dict[str, bytes], *, clean_log: bool = True, rtp_start: int = RTP_START, rtp_end: int = RTP_END, stun: str = STUN) -> None:
    if clean_log:
        shutil.rmtree(root / "log", ignore_errors=True)
    for name in ("etc", "lib", "run", "log", "spool", "cache", "agi-bin"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for name, text in _infra_config(root, rtp_start=rtp_start, rtp_end=rtp_end, stun=stun).items():
        _atomic_write(root / "etc" / name, text)
    _write_dialplan(root, dialplan, keys["ari"])


class SipBridge:
    """Жизненный цикл моста одного Home Assistant."""

    def __init__(self, env: Host, assets: AssetStore, on_event: Any = None) -> None:
        self._env, self._assets, self._on_event = env, assets, on_event
        self._root = env.path(STORE_DIR)
        self._proc: asyncio.subprocess.Process | None = None
        self._drain: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._task: asyncio.Task[None] | None = None
        self._restart_task: asyncio.Task[None] | None = None
        self._ready = self._adopted = self._wanted = False
        self._intercom_cfg: dict[str, Any] = {}
        self._dialplan_versions: dict[str, str] = {}
        self._written: dict[str, str] | None = None
        self._written_rtp: tuple[int, int, str] | None = None
        self._log: deque[str] = deque(maxlen=LOG_TAIL)
        self._why = "выключен в конфиге объекта"
        self._keys: dict[str, str] = {}
        self._adopted_pid: int | None = None
        self._calls_secret, self._started_at, self._restart_delay = "", 0.0, RESTART_MIN_S
        self.calls: DoorCalls | None = None
        self.install_seconds: float | None = None

    def _rtp_opts(self) -> tuple[int, int, str]:
        cfg = self._intercom_cfg
        start = _bound(cfg.get("rtpStart"), RTP_START, 1024, 65000, True)
        end = _bound(cfg.get("rtpEnd"), RTP_END, start + 20, 65535, True)
        raw = cfg.get("stun")
        return start, end, raw.strip() if isinstance(raw, str) and raw.strip() else STUN

    def apply(self, config: dict[str, Any] | None) -> None:
        block = (config or {}).get("intercom")
        self._intercom_cfg = block if isinstance(block, dict) else {}
        self._wanted = self._intercom_cfg.get("sipBridge") is True
        self._dialplan_versions = _dialplan_versions(config)
        if self.calls is not None:
            self.calls.configure(self._intercom_cfg)
        if not self._wanted and self._restart_task is not None and not self._restart_task.done():
            self._restart_task.cancel()
            self._restart_task = None
        if self._task is not None and not self._task.done():
            return
        running = self.is_running()
        if self._wanted == running and not (running and self._config_changed()):
            return
        self._task = self._env.spawn(self._async_reconcile(), "mega_home sip bridge")

    def _config_changed(self) -> bool:
        return self._dialplan_versions != self._written or self._rtp_opts() != self._written_rtp

    async def _async_reconcile(self) -> None:
        async with self._lock:
            while True:
                wanted, versions, rtp = self._wanted, dict(self._dialplan_versions), self._rtp_opts()
                if wanted and not self.is_running():
                    await self._async_start(versions)
                    if not self.is_running() and self._wanted == wanted and self._dialplan_versions == versions and self._rtp_opts() == rtp:
                        return
                elif wanted and (versions != self._written or rtp != self._written_rtp):
                    if not await self._async_write(versions, clean_log=False, mark_written=False):
                        return
                    if await self._async_ctl("core reload") is None:
                        LOGGER.warning("SIP-мост: не удалось перечитать диалплан (core reload)")
                        return
                    self._written, self._written_rtp = versions, rtp
                    LOGGER.info("SIP-мост: конфигурация обновлена менеджером")
                elif not wanted and (self._proc is not None or self._ready):
                    await self._async_stop()
                    self._why = "выключен в конфиге объекта"
                else:
                    return

    async def _async_write(self, versions: dict[str, str] | None = None, *, clean_log: bool = True, mark_written: bool = True) -> bool:
        target = self._dialplan_versions if versions is None else versions
        dialplan = await self._env.run(self._read_dialplan, target)
        if dialplan is None:
            self._why = "диалплан Asterisk ещё не пришёл файлами от менеджера"
            return False
        self._keys = await self._env.run(load_secrets, self._root)
        rtp_start, rtp_end, stun = self._rtp_opts()
        await self._env.run(lambda: _write_all(self._root, self._keys, dialplan, clean_log=clean_log, rtp_start=rtp_start, rtp_end=rtp_end, stun=stun))
        if mark_written:
            self._written, self._written_rtp = dict(target), (rtp_start, rtp_end, stun)
        return True

    def _read_dialplan(self, versions: dict[str, str] | None = None) -> dict[str, bytes] | None:
        target, out = self._dialplan_versions if versions is None else versions, {}
        for key in DIALPLAN_KEYS:
            ver = target.get(key)
            if not ver or not self._assets.has(key, ver):
                return None
            out[key] = self._assets.path(key, ver).read_bytes()
        return out

    async def async_stop(self) -> None:
        self._wanted = False
        for attr in ("_restart_task", "_task"):
            task = getattr(self, attr)
            setattr(self, attr, None)
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        async with self._lock:
            await self._async_stop()

    def is_running(self) -> bool:
        return self._ready and (self._proc is None or self._proc.returncode is None)

    def state(self) -> dict[str, Any]:
        rtp_start, rtp_end, _ = self._rtp_opts()
        return {
            "enabled": self._wanted, "running": self.is_running(), "adopted": self._ready and self._adopted,
            "why": self._why if not self.is_running() else "", "sip_port": SIP_PORT,
            "ws": f"ws://{LOOPBACK}:{HTTP_PORT}/ws", "rtp": f"{rtp_start}-{rtp_end}",
            "calls": self.calls.state() if self.calls else None,
            "install_seconds": self.install_seconds, "log": list(self._log),
        }

    async def _async_start(self, versions: dict[str, str] | None = None) -> None:
        binary = await self._async_binary()
        mod_path = self._root / "etc" / "modules.conf"
        prev_mods = await self._env.run(lambda: mod_path.read_text(encoding="utf-8") if mod_path.is_file() else "")
        if not binary or not await self._async_write(versions, clean_log=True):
            return
        new_mods = await self._env.run(lambda: mod_path.read_text(encoding="utf-8") if mod_path.is_file() else "")
        if await self._async_ctl("core show uptime") is not None:
            if prev_mods and prev_mods != new_mods:
                await self._wait_stopped("core stop gracefully", 25)
                await self._wait_stopped("core stop now", 15)
                for _ in range(10):
                    if not await self._env.run(_port_busy):
                        break
                    await asyncio.sleep(0.2)
            else:
                await self._async_ctl("core reload")
                self._ready, self._adopted, self._why = True, True, ""
                self._started_at, self._restart_delay = monotonic(), RESTART_MIN_S
                self._adopted_pid = await self._env.run(host_load.find, str(self._root / "etc" / "asterisk.conf"))
                await self._start_calls()
                self._drain = asyncio.ensure_future(self._watch_adopted())
                services.register("asterisk", HTTP_PORT)
                host_load.track("sip", self._adopted_pid)
                LOGGER.info("SIP-мост: усыновлён Asterisk прошлого запуска")
                return
        busy = await self._env.run(_port_busy)
        if busy:
            self._why = f"порт {busy} занят — мост не поднимаем"
            LOGGER.warning("SIP-мост: %s", self._why)
            if self._wanted and (self._restart_task is None or self._restart_task.done()):
                self._restart_task = self._env.spawn(self._delayed_restart(RESTART_MIN_S), "mega_home sip restart")
            return
        try:
            self._proc = await asyncio.create_subprocess_exec(
                binary, "-f", "-n", "-C", str(self._root / "etc" / "asterisk.conf"),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            )
        except OSError as err:
            self._why = f"Asterisk не запустился: {err}"
            LOGGER.warning("SIP-мост: %s", self._why)
            return
        self._log.clear()
        self._drain = asyncio.ensure_future(self._read_output(self._proc))
        self._adopted = False
        host_load.track("sip", self._proc.pid)
        timeout = _bound(self._intercom_cfg.get("readyTimeoutSec"), READY_TIMEOUT, 5.0, 120.0)
        if await self._async_await_listener(timeout):
            self._ready, self._why = True, ""
            self._started_at, self._restart_delay = monotonic(), RESTART_MIN_S
            await self._start_calls()
            services.register("asterisk", HTTP_PORT)
            rtp_start, rtp_end, _ = self._rtp_opts()
            LOGGER.info("SIP-мост готов: UDP %s, WebSocket %s, медиа %s-%s", SIP_PORT, HTTP_PORT, rtp_start, rtp_end)
            return
        self._why = f"SIP-слушатель не поднялся за {timeout:.0f} с. Лог: {' | '.join(self._log) or 'пусто'}"
        LOGGER.warning("SIP-мост: %s", self._why)
        await self._async_stop()

    async def _start_calls(self) -> None:
        secret = self._keys["ari"]
        if self.calls is not None and self._calls_secret != secret:
            await self.calls.stop()
            self.calls = None
        if self.calls is None:
            self.calls, self._calls_secret = DoorCalls(self._env.session(), HTTP_PORT, secret, self._on_event, env=self._env), secret
        self.calls.configure(self._intercom_cfg)
        self.calls.start()

    async def _async_stop(self) -> None:
        if self.calls is not None:
            await self.calls.stop()
        ready, adopted = self._ready, self._adopted
        self._ready = self._adopted = False
        self._adopted_pid = None
        services.unregister("asterisk")
        host_load.untrack("sip")
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=10)
                except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041 - 3.9/3.10 keep these distinct
                    proc.kill()
                    await proc.wait()
        elif ready and adopted:
            await self._async_ctl("core stop now")
        drain, self._drain = self._drain, None
        if drain is not None and drain is not asyncio.current_task():
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain

    async def _async_binary(self) -> str | None:
        which = self._env.run
        if binary := await which(shutil.which, "asterisk"):
            return binary
        apk = await which(shutil.which, "apk")
        if not apk:
            self._why = "в системе нет ни Asterisk, ни apk — поставить нечем"
            LOGGER.warning("SIP-мост: %s", self._why)
            return None
        LOGGER.info("SIP-мост: ставлю %s", " ".join(PACKAGES))
        started = monotonic()
        code, output = await _run([apk, "add", "--no-cache", *PACKAGES], INSTALL_TIMEOUT)
        self.install_seconds = round(monotonic() - started, 1)
        binary = await which(shutil.which, "asterisk")
        if code != 0 or not binary:
            tail = " | ".join(output.strip().splitlines()[-5:]) or "без вывода"
            self._why = f"пакеты не поставились (код {code}, {self.install_seconds} с): {tail}"
            LOGGER.warning("SIP-мост: %s", self._why)
            return None
        LOGGER.info("SIP-мост: пакеты поставлены за %s с", self.install_seconds)
        return binary

    async def _async_await_listener(self, timeout: float = READY_TIMEOUT) -> bool:
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            if self._proc is None or self._proc.returncode is not None:
                return False
            answer = await self._async_ctl("pjsip show transports")
            if answer and "transport-udp" in answer:
                return True
            await asyncio.sleep(0.5)
        return False

    async def _async_ctl(self, command: str) -> str | None:
        binary = await self._env.run(shutil.which, "asterisk")
        if not binary:
            return None
        code, output = await _run([binary, "-n", "-C", str(self._root / "etc" / "asterisk.conf"), "-rx", command], 10)
        return output if code == 0 else None

    async def _read_output(self, proc: asyncio.subprocess.Process) -> None:
        if proc.stdout is None:
            return
        try:
            async for line in proc.stdout:
                if text := line.decode(errors="ignore").strip():
                    self._log.append(text)
                    LOGGER.debug("asterisk: %s", text)
            await proc.wait()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - чтение лога не роняет интеграцию
            LOGGER.debug("SIP-мост: чтение вывода остановлено", exc_info=True)
            return
        if self._proc is proc:
            await self._on_proc_exit(proc)

    async def _wait_stopped(self, cmd: str, tries: int) -> None:
        if await self._async_ctl("core show uptime") is None:
            return
        await self._async_ctl(cmd)
        for _ in range(tries):
            await asyncio.sleep(0.2)
            if await self._async_ctl("core show uptime") is None:
                return

    async def _adopted_alive(self) -> bool:
        if self.calls is not None and await self.calls.alive():
            return True
        if self._adopted_pid and Path("/proc").is_dir():
            try:
                if b"asterisk" not in Path(f"/proc/{self._adopted_pid}/cmdline").read_bytes():
                    return False
            except FileNotFoundError:
                return False
            except OSError:
                pass
        return await self._async_ctl("core show uptime") is not None

    async def _watch_adopted(self) -> None:
        """Следить за усыновлённым Asterisk через ARI (`/asterisk/info`) и `/proc/{pid}`, без `asterisk -rx` каждые 30 с."""
        try:
            while self._ready and self._adopted:
                await asyncio.sleep(30.0)
                if not self._ready or not self._adopted:
                    return
                if not await self._adopted_alive():
                    await self._on_exit("усыновлённый Asterisk остановился")
                    return
        except asyncio.CancelledError:
            raise

    async def _on_proc_exit(self, proc: asyncio.subprocess.Process) -> None:
        await self._on_exit(f"Asterisk завершился с кодом {proc.returncode}")

    async def _on_exit(self, reason: str) -> None:
        self._proc = None
        was_ready = self._ready
        self._ready = self._adopted = False
        self._adopted_pid = None
        services.unregister("asterisk")
        host_load.untrack("sip")
        if self.calls is not None:
            await self.calls.stop()
        if not was_ready or not self._wanted:
            return
        self._why = reason
        LOGGER.warning("SIP-мост: %s — перезапуск", self._why)
        if monotonic() - self._started_at >= HEALTHY_UPTIME_S:
            self._restart_delay = RESTART_MIN_S
        delay = self._restart_delay
        self._restart_delay = min(self._restart_delay * 2, RESTART_MAX_S)
        if self._restart_task is None or self._restart_task.done():
            self._restart_task = self._env.spawn(self._delayed_restart(delay), "mega_home sip restart")

    async def _delayed_restart(self, delay: float) -> None:
        await asyncio.sleep(delay)
        if self._wanted and not self.is_running() and (self._task is None or self._task.done()):
            self._task = self._env.spawn(self._async_reconcile(), "mega_home sip bridge")


async def _run(argv: list[str], timeout: float) -> tuple[int, str]:
    try:
        proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    except OSError as err:
        return -1, str(err)
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except (asyncio.TimeoutError, TimeoutError):  # noqa: UP041 - 3.9/3.10 keep these distinct
        proc.kill()
        await proc.wait()
        return -1, f"не уложилось в {timeout:.0f} с"
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    return proc.returncode or 0, output.decode(errors="ignore")


def _port_busy() -> str:
    return services.port_busy(((socket.SOCK_DGRAM, SIP_PORT, f"UDP {SIP_PORT}"), (socket.SOCK_STREAM, HTTP_PORT, f"TCP {HTTP_PORT}")))
