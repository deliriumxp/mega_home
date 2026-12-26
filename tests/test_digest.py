"""Эталон RFC 7616 §3.9.1: MD5 и SHA-256 на тех же значениях, что в тексте RFC."""

from __future__ import annotations

from mega_home.core import digest

USERNAME = "Mufasa"
REALM = "http-auth@example.org"
PASSWORD = "Circle of Life"
NONCE = "7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v"
OPAQUE = "FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS"
CNONCE = "f2/wE4q74E6zIJEtWaHKaf5wv/H5QzzpXusqGemxURZJ"
URI = "/dir/index.html"


def _challenge(algorithm: str) -> dict[str, str]:
    return {
        "realm": REALM,
        "qop": "auth, auth-int",
        "algorithm": algorithm,
        "nonce": NONCE,
        "opaque": OPAQUE,
    }


def test_разбор_вызова_www_authenticate() -> None:
    header = (
        'Digest realm="http-auth@example.org", qop="auth, auth-int", '
        'algorithm=MD5, nonce="7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v", '
        'opaque="FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS"'
    )
    parsed = digest.parse_www_auth(header)
    assert parsed["realm"] == REALM
    assert parsed["nonce"] == NONCE
    assert parsed["opaque"] == OPAQUE
    assert parsed["algorithm"] == "MD5"
    assert parsed["qop"] == "auth, auth-int"


def test_md5_ответ_совпадает_с_рфс() -> None:
    header = digest.authorization(
        "GET", URI, USERNAME, PASSWORD, _challenge("MD5"), cnonce=CNONCE, nc=1
    )
    assert 'response="8ca523f5e9506fed4657c9700eebdbec"' in header
    assert f'username="{USERNAME}"' in header
    assert f'nonce="{NONCE}"' in header
    assert f'uri="{URI}"' in header
    assert "qop=auth" in header
    assert "nc=00000001" in header
    assert f'cnonce="{CNONCE}"' in header
    assert f'opaque="{OPAQUE}"' in header


def test_sha256_ответ_совпадает_с_рфс() -> None:
    header = digest.authorization(
        "GET", URI, USERNAME, PASSWORD, _challenge("SHA-256"), cnonce=CNONCE, nc=1
    )
    assert (
        'response="753927fa0e85d155564e2e272a28d1802ca10daf4496794697cf8db5856cb6c1"'
        in header
    )
    assert "algorithm=SHA-256" in header


def test_пароль_и_учётка_не_в_исключении() -> None:
    """Ошибку разбора текстом пароль и логин не несут — только формат."""
    try:
        digest.parse_www_auth("Basic realm=x")
    except ValueError as err:
        assert PASSWORD not in str(err)
        assert USERNAME not in str(err)


def test_digest_cache_лимит_и_инвалидация() -> None:
    cache = digest.DigestCache(max_entries=2)
    hdr = 'Digest realm="r", nonce="n1", qop="auth"'
    k1 = ("10.0.0.1", 80, False, "u")
    k2 = ("10.0.0.2", 80, False, "u")
    k3 = ("10.0.0.3", 80, False, "u")
    assert cache.remember(k1, hdr) is not None
    assert cache.remember(k2, hdr) is not None
    assert "nc=00000002" in (cache.header_for(k1, "GET", "/a", "u", "p") or "")
    assert cache.remember(k3, hdr) is not None
    # Вытеснен давно не использованный k2 (k1 обновился вызовом header_for).
    assert cache.header_for(k2, "GET", "/a", "u", "p") is None
    assert cache.header_for(k1, "GET", "/a", "u", "p") is not None
    cache.invalidate(k1)
    assert cache.header_for(k1, "GET", "/a", "u", "p") is None
    assert cache.remember(k3, "Basic realm=x") is None
    assert cache.header_for(k3, "GET", "/a", "u", "p") is None


def test_connect_digest_cache_экономит_rtt_и_обновляет_на_stale() -> None:
    import asyncio
    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from mega_home.core import connect as connect_mod

    async def scenario() -> None:
        digest.clear_cache()
        calls: list[dict[str, str]] = []
        state = {"nonce": "n1", "stale_once": False, "drop_header": False}

        async def handle(request: web.Request) -> web.Response:
            auth = request.headers.get("Authorization", "")
            calls.append({"path": request.path_qs, "auth": auth})
            if state["drop_header"]:
                return web.Response(status=401, text="no header")
            if not auth.startswith("Digest "):
                return web.Response(
                    status=401,
                    headers={"WWW-Authenticate": f'Digest realm="{REALM}", nonce="{state["nonce"]}", qop="auth"'},
                )
            got = digest.parse_www_auth(auth)
            if state["stale_once"] or got.get("nonce") != state["nonce"]:
                state["stale_once"] = False
                state["nonce"] = "n2"
                return web.Response(
                    status=401,
                    headers={"WWW-Authenticate": f'Digest realm="{REALM}", nonce="n2", stale=true, qop="auth"'},
                )
            expected = digest.authorization(
                request.method, request.path_qs, USERNAME, PASSWORD,
                {"realm": REALM, "nonce": state["nonce"], "qop": "auth"},
                cnonce=got["cnonce"], nc=int(got["nc"], 16),
            )
            assert digest.parse_www_auth(expected)["response"] == got["response"]
            return web.Response(text="ok")

        app = web.Application()
        app.router.add_get("/x", handle)
        from mega_home.core import services
        async with TestServer(app) as server:
            services.register("testcam", server.port)
            try:
                call = connect_mod.prepare_http({
                    "kind": "http", "host": "testcam", "port": server.port, "path": "/x",
                    "auth": {"type": "digest", "user": USERNAME, "pass": PASSWORD},
                })
                timeout = aiohttp.ClientTimeout(total=5.0)
                async with aiohttp.ClientSession() as session:
                    # 1-й запрос: 401 -> 200 (2 HTTP-вызова, nc=1).
                    async with await connect_mod.http_send(session, call, timeout) as r1:
                        assert r1.status == 200
                    assert len(calls) == 2
                    assert calls[0]["auth"] == ""
                    assert "nc=00000001" in calls[1]["auth"]

                    # 2-й запрос: сразу Authorization с nc=2 за 1 вызов.
                    calls.clear()
                    async with await connect_mod.http_send(session, call, timeout) as r2:
                        assert r2.status == 200
                    assert len(calls) == 1
                    assert "nc=00000002" in calls[0]["auth"]
                    assert 'nonce="n1"' in calls[0]["auth"]

                    # 3-й запрос: stale=true -> автообновление на n2 и повтор с nc=1.
                    calls.clear()
                    state["stale_once"] = True
                    async with await connect_mod.http_send(session, call, timeout) as r3:
                        assert r3.status == 200
                    assert len(calls) == 2
                    assert "nc=00000003" in calls[0]["auth"] and 'nonce="n1"' in calls[0]["auth"]
                    assert "nc=00000001" in calls[1]["auth"] and 'nonce="n2"' in calls[1]["auth"]

                    # 4-й запрос: снова 1 вызов с n2 и nc=2.
                    calls.clear()
                    async with await connect_mod.http_send(session, call, timeout) as r4:
                        assert r4.status == 200
                    assert len(calls) == 1
                    assert "nc=00000002" in calls[0]["auth"] and 'nonce="n2"' in calls[0]["auth"]

                    # 5-й запрос: 401 без WWW-Authenticate сбрасывает кэш.
                    calls.clear()
                    state["drop_header"] = True
                    async with await connect_mod.http_send(session, call, timeout) as r5:
                        assert r5.status == 401
                    state["drop_header"] = False
                    calls.clear()
                    async with await connect_mod.http_send(session, call, timeout) as r6:
                        assert r6.status == 200
                    assert len(calls) == 2 and calls[0]["auth"] == ""
            finally:
                services.unregister("testcam")
                digest.clear_cache()

    asyncio.run(scenario())


def test_digest_cache_учитывает_domain() -> None:
    cache = digest.DigestCache(max_entries=4)
    key = ("10.0.0.9", 80, False, "u")
    assert cache.remember(key, 'Digest realm="r", nonce="n1", domain="/api /v2", qop="auth"') is not None
    # Вне domain заголовок не подставляется и nc не растёт.
    assert cache.header_for(key, "GET", "/other/x", "u", "p") is None
    assert cache.header_for(key, "GET", "/api2/x", "u", "p") is None
    hdr = cache.header_for(key, "GET", "/api/info?a=1", "u", "p")
    assert hdr is not None and "nc=00000002" in hdr
    hdr2 = cache.header_for(key, "GET", "/v2", "u", "p")
    assert hdr2 is not None and "nc=00000003" in hdr2


def test_connect_digest_cache_не_сбрасывается_на_cancelled_error() -> None:
    import asyncio
    import aiohttp
    import pytest
    from mega_home.core import connect as connect_mod

    async def scenario() -> None:
        digest.clear_cache()
        try:
            call = connect_mod.prepare_http({
                "kind": "http", "host": "192.168.1.50", "port": 80, "path": "/x",
                "auth": {"type": "digest", "user": USERNAME, "pass": PASSWORD},
            })
            assert digest.remember(call, f'Digest realm="{REALM}", nonce="n1", qop="auth"') is not None

            class _CancelledSession:
                async def request(self, *_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
                    raise asyncio.CancelledError

            with pytest.raises(asyncio.CancelledError):
                await connect_mod.http_send(_CancelledSession(), call, aiohttp.ClientTimeout(total=1.0))  # type: ignore[arg-type]
            # Кэш остался жив: CancelledError соседнего long-poll его не сбросил.
            assert digest.cached_header(call) is not None
        finally:
            digest.clear_cache()

    asyncio.run(scenario())
