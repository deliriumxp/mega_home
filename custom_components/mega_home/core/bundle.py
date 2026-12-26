"""The resident app bundle: thin `PackageStore` subclass served from disk.

Интерфейс жильца приезжает данными с менеджера по манифесту (`manifest_fetch.py`)
и раздаётся с диска без перезапуска Home Assistant.
"""

from __future__ import annotations

from .api import ManagerClient
from .host import Host
from .manifest_fetch import (
    DEFAULT_CONCURRENCY as DOWNLOAD_CONCURRENCY,
    DEFAULT_RETRIES as FILE_RETRIES,
    DEFAULT_RETRY_DELAY as FILE_RETRY_DELAY,
)
from .package_store import PARTIAL_STALE_S, PackageStore

BUNDLE_DIR = "mega_home_www"
KEEP_VERSIONS = 2
MAX_FILES = 1000
MAX_TOTAL_BYTES = 32 * 1024 * 1024


class BundleStore(PackageStore):
    """Keeps downloaded bundle versions and says which one to serve."""

    def __init__(self, env: Host, client: ManagerClient) -> None:
        self._client = client
        super().__init__(
            env,
            lambda: self._client.async_app_manifest(),
            lambda path: self._client.async_app_file(path),
            dirname=BUNDLE_DIR,
            marker="index.html",
            max_files=MAX_FILES,
            max_total_bytes=MAX_TOTAL_BYTES,
            keep_versions=KEEP_VERSIONS,
            legacy_dir=env.path(BUNDLE_DIR),
            retry_delay=FILE_RETRY_DELAY,
            stream_file=getattr(client, "async_app_file_stream", None),
        )
