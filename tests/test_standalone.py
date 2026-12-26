"""Замки и сквозные тесты автономного адаптера Mega Home без Home Assistant."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import web

from mega_home.core import host as core_host
from mega_home.core.const import INTEGRATION_VERSION
from mega_home.standalone import http as standalone_http
from mega_home.standalone.runtime import StandaloneCoordinator
from test_routes import ALLOWED as ALLOWED_ROUTES
from test_thin_gateway import _ops_from

PACKAGE = Path(__file__).resolve().parents[1] / "custom_components" / "mega_home"
STANDALONE_DIR = PACKAGE / "standalone"
DAEMON = PACKAGE / "daemon.py"
FORBIDDEN = {"homeassistant", "voluptuous"}


def _import_offences(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text("utf-8"))):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in FORBIDDEN]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            if (node.module or "").split(".")[0] in FORBIDDEN:
                found.append(node.module or "")
    return found


def test_автономный_адаптер_без_импортов_ha() -> None:
    """Замок: `daemon.py` и `standalone/*.py` не тянут `homeassistant` и `voluptuous`."""
    files = [DAEMON, *sorted(STANDALONE_DIR.glob("*.py"))]
    assert len(files) >= 6
    offences = {p.name: _import_offences(p) for p in files}
    assert {k: v for k, v in offences.items() if v} == {}


def test_маршруты_совпадают_с_замком_интеграции(tmp_path: Path) -> None:
    """Замок: набор маршрутов автономного HTTP-сервера равен `ALLOWED` в `test_routes.py`."""

    async def check() -> None:
        coord = StandaloneCoordinator(tmp_path, "http://127.0.0.1:9999", "tok")
        try:
            app = coord.init_subsystems()
            registered = {res.canonical for res in app.router.resources()} - {"/mega-home/", "/mega-home/icons"}
            expected_canonical = {re.sub(r":[^}]+", "", route) for route in ALLOWED_ROUTES}
            assert set(standalone_http.ROUTE_PATTERNS) == ALLOWED_ROUTES
            assert set(coord.routes) == ALLOWED_ROUTES
            assert registered == expected_canonical
        finally:
            await coord.env.close()

    asyncio.run(check())


def test_операции_канала_не_растут_молча() -> None:
    """Замок: автономный канал наследует `BaseLink` и не дублирует диспетчер операций."""
    from mega_home.link import BaseLink
    from mega_home.standalone.link import StandaloneLink

    assert issubclass(StandaloneLink, BaseLink)
    assert _ops_from(STANDALONE_DIR / "link.py") == set()


def test_daemon_check_в_чистом_подпроцессе_без_ha(tmp_path: Path) -> None:
    """Реальный запуск `daemon.py --check` без `tests/conftest.py` и без пакета `homeassistant`."""
    for idx, payload in enumerate(
        (
            {"key": "https://mm.example.ru#secret-token"},
            {"manager_url": "http://127.0.0.1:8055/", "token": "secret-token", "port": 8191, "verify_ssl": False},
        )
    ):
        cfg = tmp_path / f"config-{idx}.json"
        cfg.write_text(json.dumps(payload), "utf-8")
        proc = subprocess.run(
            [sys.executable, str(DAEMON), "--config", str(cfg), "--check"],
            env={"PATH": os.environ.get("PATH", "")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"key": "no-separator"}), "utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(DAEMON), "--config", str(bad), "--check"],
        env={"PATH": os.environ.get("PATH", "")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0


def test_сквозная_работа_и_самообновление(tmp_path: Path) -> None:
    """Сквозной цикл: hello без HA, запросы по каналу, локальный HTTP, бандл и self-update."""

    async def run() -> None:
        token = "obj-token-123"
        bundle_html = b"<!doctype html><html><body>OK-BUNDLE</body></html>"
        bundle_manifest = {
            "version": "sha256:abc123",
            "files": [
                {
                    "path": "index.html",
                    "sha256": hashlib.sha256(bundle_html).hexdigest(),
                    "bytes": len(bundle_html),
                }
            ],
        }
        home_config = {
            "version": "cfg-v1",
            "home": {"name": "Тестовый дом"},
            "floors": [],
            "rooms": [{"id": "r1", "name": "Гостиная"}],
            "scenarios": [],
            "tiles": [],
        }

        pkg_dir = tmp_path / "package"
        pkg_dir.mkdir()
        (pkg_dir / "manifest.json").write_text(json.dumps({"version": INTEGRATION_VERSION}), "utf-8")
        (pkg_dir / "__init__.py").write_text("# stub\n", "utf-8")
        (pkg_dir / "daemon.py").write_text("# stub\n", "utf-8")

        new_files = {
            "manifest.json": json.dumps({"version": "99.0.0"}).encode("utf-8"),
            "__init__.py": b"# updated\n",
            "daemon.py": b"# updated daemon\n",
        }
        integ_manifest = {
            "version": "99.0.0",
            "files": [
                {"path": path, "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
                for path, content in new_files.items()
            ],
        }

        hellos: list[dict[str, Any]] = []
        ws_responses: list[dict[str, Any]] = []
        hello_arrived = asyncio.Event()
        ws_done = asyncio.Event()

        def authorized(request: web.Request) -> bool:
            return request.headers.get("Authorization") == f"Bearer {token}"

        async def handle_version(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            return web.json_response({"version": home_config["version"]})

        async def handle_config(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            return web.json_response(home_config)

        async def handle_app_manifest(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            return web.json_response(bundle_manifest)

        async def handle_app_file(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            if request.query.get("path") == "index.html":
                return web.Response(body=bundle_html)
            return web.Response(status=404)

        async def handle_integ_manifest(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            return web.json_response(integ_manifest)

        async def handle_integ_file(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            rel = request.query.get("path", "")
            if rel in new_files:
                return web.Response(body=new_files[rel])
            return web.Response(status=404)

        async def handle_agent(request: web.Request) -> web.Response:
            if not authorized(request):
                return web.Response(status=401)
            return web.json_response({"unchanged": True, "version": None})

        async def handle_ws(request: web.Request) -> web.WebSocketResponse:
            if not authorized(request):
                raise web.HTTPUnauthorized()
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            first = await ws.receive_json()
            hellos.append(first)
            hello_arrived.set()

            await ws.send_json({"t": "req", "id": "req-cfg", "op": "config", "payload": {}})
            ws_responses.append(await ws.receive_json())
            await ws.send_json({"t": "req", "id": "req-st", "op": "states", "payload": {}})
            ws_responses.append(await ws.receive_json())
            ws_done.set()

            async for _msg in ws:
                pass
            return ws

        manager = web.Application()
        manager.router.add_get("/inbound/home-config/version", handle_version)
        manager.router.add_get("/inbound/home-config", handle_config)
        manager.router.add_get("/inbound/home-config/app/manifest", handle_app_manifest)
        manager.router.add_get("/inbound/home-config/app/file", handle_app_file)
        manager.router.add_get("/inbound/home-config/integration/manifest", handle_integ_manifest)
        manager.router.add_get("/inbound/home-config/integration/file", handle_integ_file)
        manager.router.add_post("/inbound/home-config/agent", handle_agent)
        manager.router.add_get("/inbound/home", handle_ws)

        runner = web.AppRunner(manager, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        mgr_port = int(runner.addresses[0][1])

        restarted = asyncio.Event()
        coord = StandaloneCoordinator(
            tmp_path / "storage",
            f"http://127.0.0.1:{mgr_port}",
            token,
            host="127.0.0.1",
            port=0,
            package_dir=pkg_dir,
            restart=restarted.set,
        )

        orig_save_period = core_host.SAVE_PERIOD_S
        try:
            await coord.async_start()
            await asyncio.wait_for(hello_arrived.wait(), timeout=5.0)
            await asyncio.wait_for(ws_done.wait(), timeout=5.0)

            hello = hellos[0]
            assert hello["t"] == "hello"
            assert hello["version"] == INTEGRATION_VERSION
            assert hello["ha"] is None
            assert hello["door"] == {"port": coord.bound_port, "ssl": False}
            assert hello["host"]["installation_type"] == "standalone"

            by_id = {frame["id"]: frame for frame in ws_responses}
            assert by_id["req-cfg"]["ok"] is True
            assert by_id["req-cfg"]["payload"]["home"]["name"] == "Тестовый дом"
            assert by_id["req-st"]["ok"] is True
            assert by_id["req-st"]["payload"]["configVersion"] == "cfg-v1"

            async with aiohttp.ClientSession() as client:
                base = f"http://127.0.0.1:{coord.bound_port}"
                async with client.get(f"{base}/mega-home/", allow_redirects=False) as resp:
                    assert resp.status == 302
                    location = resp.headers["Location"]
                    assert location == f"/mega-home/v/{coord.bundle.version}/"
                async with client.get(f"{base}{location}") as resp:
                    assert resp.status == 200
                    assert await resp.read() == bundle_html
                async with client.get(f"{base}/mega-home/api/config") as resp:
                    assert resp.status == 200
                    cfg_json = await resp.json()
                    assert cfg_json["home"]["name"] == "Тестовый дом"
                    assert cfg_json["integration"]["version"] == INTEGRATION_VERSION

            update_result = await coord.self_update("99.0.0")
            assert update_result["installing"] is True
            assert update_result["restarting"] is True
            assert update_result["onDisk"] == "99.0.0"
            assert json.loads((pkg_dir / "manifest.json").read_text("utf-8"))["version"] == "99.0.0"
            assert (pkg_dir / "daemon.py").read_bytes() == new_files["daemon.py"]
            await asyncio.wait_for(restarted.wait(), timeout=5.0)
        finally:
            core_host.SAVE_PERIOD_S = orig_save_period
            await coord.async_stop()
            await runner.cleanup()

    asyncio.run(run())


def _is_runtime_type_operand(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return node.value.id in {
            "dict", "list", "tuple", "set", "frozenset", "type",
            "Callable", "Awaitable", "Mapping", "Sequence",
            "Iterable", "Iterator", "AsyncIterator", "Coroutine",
        }
    if isinstance(node, ast.Name) and re.match(r"^[A-Z][a-z]", node.id):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _is_runtime_type_operand(node.left) or _is_runtime_type_operand(node.right)
    return False


def _py39_compat_offences(path: Path) -> list[str]:
    tree = ast.parse(path.read_text("utf-8"), filename=path.name)
    has_future = any(
        isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names)
        for n in tree.body
    )
    ann_ids: set[int] = set()
    tc_ids: set[int] = set()

    def mark(node: ast.AST, target: set[int]) -> None:
        for child in ast.walk(node):
            target.add(id(child))

    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            t = node.test
            if (isinstance(t, ast.Name) and t.id == "TYPE_CHECKING") or (
                isinstance(t, ast.Attribute) and t.attr == "TYPE_CHECKING"
            ):
                for stmt in node.body:
                    mark(stmt, tc_ids)
        if has_future:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.returns:
                    mark(node.returns, ann_ids)
                for arg in (
                    *node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                    *([node.args.vararg] if node.args.vararg else []),
                    *([node.args.kwarg] if node.args.kwarg else []),
                ):
                    if arg.annotation:
                        mark(arg.annotation, ann_ids)
            elif isinstance(node, ast.AnnAssign) and node.annotation:
                mark(node.annotation, ann_ids)

    found: list[str] = []
    if not has_future and any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign)) for n in ast.walk(tree)):
        found.append("missing `from __future__ import annotations`")

    match_cls = getattr(ast, "Match", ())
    alias_cls = getattr(ast, "TypeAlias", ())
    trystar_cls = getattr(ast, "TryStar", ())
    py310_typing = {
        "TypeAlias", "Self", "Never", "TypeGuard", "ParamSpec", "Required",
        "NotRequired", "override", "assert_never", "LiteralString", "TypeVarTuple", "Unpack", "Concatenate",
    }
    pillow_91 = {"Resampling", "Transform", "Transpose", "Dither", "Palette", "Quantize"}

    for node in ast.walk(tree):
        if id(node) in tc_ids:
            continue
        if (match_cls and isinstance(node, match_cls)) or (alias_cls and isinstance(node, alias_cls)) or (trystar_cls and isinstance(node, trystar_cls)):
            found.append(f"L{node.lineno}: Python 3.10+ syntax {type(node).__name__}")
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            caught: list[str] = []
            for sub in ast.walk(node.type):
                if isinstance(sub, ast.Name):
                    caught.append(sub.id)
                elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
                    caught.append(f"{sub.value.id}.{sub.attr}")
            if "TimeoutError" in caught and "asyncio.TimeoutError" not in caught:
                found.append(f"L{node.lineno}: TimeoutError without asyncio.TimeoutError (Python 3.9)")
        elif path.name == "link.py" and isinstance(node, ast.AsyncWith):
            found.append(f"L{node.lineno}: async with on aiohttp WS breaks aiohttp 3.7")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr) and id(node) not in ann_ids:
            if _is_runtime_type_operand(node.left) or _is_runtime_type_operand(node.right):
                found.append(f"L{node.lineno}: runtime PEP 604 union `|`")
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else ""
            kws = {kw.arg for kw in node.keywords if kw.arg}
            if fn == "dataclass" and (kws & {"slots", "kw_only", "match_args", "weakref_slot"}):
                found.append(f"L{node.lineno}: dataclass({sorted(kws & {'slots', 'kw_only', 'match_args', 'weakref_slot'})})")
            if fn == "zip" and "strict" in kws:
                found.append(f"L{node.lineno}: zip(strict=...)")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = {a.name for a in node.names}
            if (
                (mod == "typing" and (names & py310_typing))
                or (mod == "datetime" and "UTC" in names)
                or (mod == "enum" and "StrEnum" in names)
                or (mod == "asyncio" and (names & {"timeout", "timeout_at", "TaskGroup", "Runner", "Barrier"}))
                or (mod == "itertools" and (names & {"pairwise", "batched"}))
                or mod == "tomllib"
            ):
                found.append(f"L{node.lineno}: Python 3.10+ import from {mod}")
        elif isinstance(node, ast.Import):
            if any(a.name == "tomllib" for a in node.names):
                found.append(f"L{node.lineno}: import tomllib")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base, attr = node.value.id, node.attr
            if (
                (base == "Image" and attr in pillow_91)
                or (base == "asyncio" and attr in {"timeout", "timeout_at", "TaskGroup", "Runner", "Barrier"})
                or (base == "datetime" and attr == "UTC")
                or (base == "enum" and attr == "StrEnum")
                or (base == "itertools" and attr in {"pairwise", "batched"})
                or (base == "hashlib" and attr == "file_digest")
                or (base == "web" and attr == "AppKey")
            ):
                found.append(f"L{node.lineno}: {base}.{attr}")
    return found


def test_синтаксис_всего_пакета_совместим_с_python_3_9() -> None:
    """Замок: `standalone/update.py` компилирует все `.py` пакета на Python 3.9 (Wiren Board)."""
    errors: dict[str, str] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        try:
            ast.parse(path.read_text("utf-8"), filename=rel, feature_version=(3, 9))
        except SyntaxError as err:
            errors[rel] = f"L{err.lineno}: {err.msg}"
    assert errors == {}


def test_совместимость_с_python_3_9_и_debian_bullseye() -> None:
    """Замок: код автономной службы и ядра совместим с Python 3.9 и Pillow 8.1 на Debian 11 Bullseye."""
    compat_files = [
        DAEMON,
        PACKAGE / "link.py",
        PACKAGE / "host_system.py",
        PACKAGE / "setup_key.py",
        PACKAGE / "wb_local.py",
        *sorted(STANDALONE_DIR.glob("*.py")),
        *sorted((PACKAGE / "core").glob("*.py")),
        PACKAGE / "providers" / "music_flow_feed.py",
    ]
    offences = {p.relative_to(PACKAGE).as_posix(): found for p in compat_files if (found := _py39_compat_offences(p))}
    assert offences == {}


def test_работа_без_appkey_и_resampling_как_на_bullseye(monkeypatch: Any, tmp_path: Path) -> None:
    """Эмуляция Debian Bullseye: отсутствие `web.AppKey` (aiohttp 3.7) и `Image.Resampling`/`Transform` (Pillow 8.1)."""
    from PIL import Image
    from mega_home.core import imaging
    from video_engine import recorder_api, recorder_probe

    monkeypatch.delattr(web, "AppKey", raising=False)
    monkeypatch.delattr(Image, "Resampling", raising=False)
    monkeypatch.delattr(Image, "Transform", raising=False)
    try:
        importlib.reload(recorder_probe)
        importlib.reload(recorder_api)
        assert recorder_probe._RECORDER == "probe_recorder"  # noqa: SLF001
        assert recorder_api._RECORDER == "recorder"  # noqa: SLF001

        src = tmp_path / "src.jpg"
        Image.new("RGB", (64, 48), (10, 20, 30)).save(src, "JPEG")
        rendered = imaging.render(src, imaging.Look(side=32, blur=2, gray=True, dim=10))
        assert rendered
    finally:
        monkeypatch.undo()
        importlib.reload(recorder_probe)
        importlib.reload(recorder_api)
