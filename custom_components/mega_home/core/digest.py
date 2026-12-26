"""Digest-аутентификация HTTP по RFC 7616 — свой разбор, без `aiohttp.DigestAuthMiddleware`.

⚠ Зачем свой разбор, а не библиотечный. `DigestAuthMiddleware` есть в `aiohttp`
только с 3.12, а версию `aiohttp` на объекте задаёт Home Assistant, не мы: на
старом HA вызов панели Akuvox (у неё Digest, не Basic) тихо остался бы без
входа. Алгоритм стандартный и небольшой — держать его здесь дешевле, чем
требовать апгрейд платформы ради одного вызывающего.

Поддержаны MD5 и SHA-256, `qop=auth` (единственный, что встречается на
объектах). Вариантов `-sess` нет — устройства их не присылают.

⚠ Слова `md5`/`sha256`/`nonce` здесь законны и попадают в исключение замка 1
(`tests/test_thin_gateway.py`, рядом с `sip_*.py`): это стандарт HTTP, а не
вендорский код.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import secrets
from typing import Any
from urllib.parse import urlsplit


def parse_www_auth(header: str) -> dict[str, str]:
    """Разобрать заголовок `WWW-Authenticate: Digest ...` в словарь параметров."""
    prefix = "digest "
    if not header.lower().startswith(prefix):
        raise ValueError("не Digest-вызов")
    out: dict[str, str] = {}
    for part in _split_params(header[len(prefix) :]):
        if "=" not in part:
            continue
        key, _, value = part.partition("=")
        key = key.strip().lower()
        value = value.strip()
        if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
            value = value[1:-1]
        if key:
            out[key] = value
    return out


def _split_params(rest: str) -> list[str]:
    """Разбить по запятой, не трогая запятые внутри кавычек (список qop)."""
    parts: list[str] = []
    current: list[str] = []
    quoted = False
    for char in rest:
        if char == '"':
            quoted = not quoted
            current.append(char)
        elif char == "," and not quoted:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current))
    return parts


def _digest_hex(algorithm: str, text: str) -> str:
    name = "sha256" if algorithm.upper().replace("-SESS", "") == "SHA-256" else "md5"
    return hashlib.new(name, text.encode("utf-8")).hexdigest()


def authorization(
    method: str,
    uri: str,
    username: str,
    password: str,
    challenge: dict[str, str],
    *,
    cnonce: str | None = None,
    nc: int = 1,
) -> str:
    """Заголовок `Authorization` в ответ на `WWW-Authenticate` устройства."""
    realm = challenge.get("realm", "")
    nonce = challenge.get("nonce", "")
    opaque = challenge.get("opaque")
    algorithm = challenge.get("algorithm", "MD5")
    offered = [q.strip() for q in challenge.get("qop", "").split(",") if q.strip()]
    qop = "auth" if "auth" in offered else (offered[0] if offered else None)
    cnonce = cnonce or secrets.token_hex(16)
    nc_value = f"{nc:08x}"

    ha1 = _digest_hex(algorithm, f"{username}:{realm}:{password}")
    ha2 = _digest_hex(algorithm, f"{method}:{uri}")
    response = (
        _digest_hex(algorithm, f"{ha1}:{nonce}:{nc_value}:{cnonce}:{qop}:{ha2}")
        if qop
        else _digest_hex(algorithm, f"{ha1}:{nonce}:{ha2}")
    )

    parts = [
        f'username="{username}"',
        f'realm="{realm}"',
        f'nonce="{nonce}"',
        f'uri="{uri}"',
        f'response="{response}"',
    ]
    if challenge.get("algorithm"):
        parts.append(f"algorithm={algorithm}")
    if qop:
        parts.append(f"qop={qop}")
        parts.append(f"nc={nc_value}")
        parts.append(f'cnonce="{cnonce}"')
    if opaque:
        parts.append(f'opaque="{opaque}"')
    return "Digest " + ", ".join(parts)


CacheKey = tuple[str, int, bool, str]


def _in_domain(uri: str, domain: str) -> bool:
    if not domain:
        return True
    path = urlsplit(uri).path or "/"
    for item in domain.split():
        base = urlsplit(item).path or "/"
        if base == "/" or path == base or path.startswith(base if base.endswith("/") else base + "/"):
            return True
    return False


class DigestCache:
    """Кэш Digest-параметров по `(host, port, tls, user)` с автоинкрементом `nc`."""

    def __init__(self, max_entries: int = 64) -> None:
        self._max, self._entries = max_entries, OrderedDict()

    def header_for(self, key: CacheKey, method: str, uri: str, username: str, password: str) -> str | None:
        if (entry := self._entries.get(key)) is None:
            return None
        params, cnonce, nc = entry[0], entry[1], entry[2]
        if not _in_domain(uri, params.get("domain", "").strip()):
            return None
        nc += 1
        self._entries[key] = (params, cnonce, nc)
        self._entries.move_to_end(key)
        return authorization(method, uri, username, password, params, cnonce=cnonce, nc=nc)

    def remember(self, key: CacheKey, www_auth: str) -> tuple[dict[str, str], str, int] | None:
        """Разобрать `WWW-Authenticate` и сохранить вызов с `nc=1`."""
        try:
            params = parse_www_auth(www_auth)
        except ValueError:
            self._entries.pop(key, None)
            return None
        if not params.get("nonce"):
            self._entries.pop(key, None)
            return None
        entry = (params, secrets.token_hex(16), 1)
        self._entries[key] = entry
        self._entries.move_to_end(key)
        while len(self._entries) > self._max:
            self._entries.popitem(last=False)
        return entry

    def invalidate(self, key: CacheKey) -> None:
        self._entries.pop(key, None)

    def clear(self) -> None:
        self._entries.clear()


_CACHE = DigestCache()


def _key_for(call: dict[str, Any]) -> CacheKey:
    parts = urlsplit(str(call.get("url") or ""))
    tls = parts.scheme == "https"
    return (parts.hostname or "", parts.port or (443 if tls else 80), tls, call["digest"][0])


def cached_header(call: dict[str, Any]) -> str | None:
    return _CACHE.header_for(_key_for(call), call["method"], call["path"], *call["digest"])


def remember(call: dict[str, Any], www_auth: str) -> str | None:
    if (entry := _CACHE.remember(_key_for(call), www_auth)) is None:
        return None
    return authorization(call["method"], call["path"], *call["digest"], entry[0], cnonce=entry[1], nc=entry[2])


def invalidate(call: dict[str, Any]) -> None:
    _CACHE.invalidate(_key_for(call))


def clear_cache() -> None:
    _CACHE.clear()
