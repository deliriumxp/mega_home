"""Быстрый разбор заголовков Matroska (`core/mkv_probe.py`) и перенос пробы в LRU-кэш записи."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pytest

from fake_host import FakeHost
from mega_home.core import mkv_probe, recorder as rec, recorder_api, storage, video_spec
from mega_home.core.video_pipeline import CameraPipeline

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="нужны ffmpeg и ffprobe")


def _ffprobe_ref(path: Path) -> tuple[float, list[float], int, float | None]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "packet=codec_type,pts_time,flags", "-of", "json", str(path)],
        text=True,
    )
    pkts = json.loads(out)["packets"]
    v = [float(p["pts_time"]) for p in pkts if p.get("codec_type") == "video"]
    k = sorted(float(p["pts_time"]) for p in pkts if p.get("codec_type") == "video" and "K" in p.get("flags", ""))
    a = [float(p["pts_time"]) for p in pkts if p.get("codec_type") == "audio"]
    return min(v), k, len(a), (a[0] if a else None)


def test_разбор_mkv_совпадает_с_ffprobe_на_разных_потоках(tmp_path: Path) -> None:
    cases = [
        ("normal.mkv", [
            "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
            "-t", "4", "-c:v", "libx264", "-g", "20", "-keyint_min", "20", "-sc_threshold", "0", "-c:a", "pcm_alaw",
        ]),
        ("mute.mkv", ["-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-t", "3", "-c:v", "libx264", "-g", "20"]),
        ("skewed.mkv", [
            "-itsoffset", "1000", "-f", "lavfi", "-t", "3", "-i", "testsrc=size=160x90:rate=10",
            "-f", "lavfi", "-t", "3", "-i", "anullsrc=r=8000:cl=mono",
            "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-g", "20", "-c:a", "pcm_alaw",
        ]),
        ("bframes.mkv", [
            "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-t", "3", "-c:v", "libx264",
            "-bf", "2", "-g", "20", "-keyint_min", "20", "-sc_threshold", "0",
        ]),
        ("seg_%03d.mkv", [
            "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
            "-t", "3", "-c:v", "libx264", "-g", "20", "-c:a", "pcm_alaw",
            "-f", "segment", "-segment_time", "10", "-segment_format", "matroska", "-reset_timestamps", "1",
        ]),
    ]
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    for name, args in cases:
        subprocess.run([ffmpeg, "-v", "error", "-y", *args, str(tmp_path / name)], check=True)
        path = tmp_path / ("seg_000.mkv" if "%" in name else name)
        got = mkv_probe.parse_mkv(path)
        v_ref, k_ref, a_cnt, _a0 = _ffprobe_ref(path)
        assert got is not None and got.has_video is True
        assert got.video_start == pytest.approx(v_ref, abs=0.002)
        assert len(got.keyframes) == len(k_ref)
        assert all(abs(a - b) < 0.002 for a, b in zip(got.keyframes, k_ref))
        assert got.has_audio is (name in ("normal.mkv", "seg_%03d.mkv") and a_cnt > 0)

    bad = tmp_path / "bad.mkv"
    bad.write_bytes(b"not mkv")
    assert mkv_probe.parse_mkv(bad) is None
    truncated = tmp_path / "trunc.mkv"
    truncated.write_bytes((tmp_path / "mute.mkv").read_bytes()[:40])
    assert mkv_probe.parse_mkv(truncated) is None
    live_tail = tmp_path / "live_tail.mkv"
    with live_tail.open("wb") as fh:
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-t", "1", "-c:v", "libx264", "-f", "matroska", "pipe:1"], stdout=fh, check=True)
    raw_live = live_tail.read_bytes()
    assert mkv_probe.parse_mkv(live_tail) is not None
    corrupt_tail = tmp_path / "corrupt_tail.mkv"
    corrupt_tail.write_bytes(raw_live + b"\x00")
    assert mkv_probe.parse_mkv(corrupt_tail) is None
    cut_id = tmp_path / "cut_id.mkv"
    cut_id.write_bytes(raw_live + b"\x40")
    assert mkv_probe.parse_mkv(cut_id) is None


@pytest.mark.real_readable
def test_проба_mkv_без_ffprobe_и_перенос_в_кэш_при_сохранении(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage, "mounted", lambda: {"/": ("/dev/sda1", "ext4"), "/proc": ("proc", "proc")})
    folder = Path(tempfile.mkdtemp(prefix="mkv-"))
    try:
        recorder = rec.Recorder(FakeHost(folder), lambda _l: (lambda: None))
        recorder.storage, recorder.local, recorder.limit = folder, True, 1024**3
        section = video_spec.video_section({
            "video": {
                "storage": str(folder), "local": True, "limitGb": 1,
                "cameras": [{"id": "cam", "streams": {"main": {"name": "m", "source": "rtsp://x"}}, "record": {"stream": "main", "mode": "continuous"}}],
            },
        })
        assert section is not None
        pipeline = CameraPipeline(recorder, section.cameras[0], folder / ".cache")
        recorder.pipelines = {"cam": pipeline}
        assert pipeline.record is not None
        sink = pipeline.record
        sink.cache.mkdir(parents=True)
        piece = sink.cache / "20261023T120000.mkv"
        ffmpeg = shutil.which("ffmpeg")
        assert ffmpeg is not None
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10", "-t", "2", "-c:v", "libx264", "-g", "10", str(piece)], check=True)
        (sink.cache / rec.SEGMENT_LIST).write_text(f"{piece},0.000000,2.000000\n")

        async def no_ffprobe(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("ffprobe не должен запускаться для корректного MKV")

        monkeypatch.setattr(recorder_api.asyncio, "create_subprocess_exec", no_ffprobe)
        asyncio.run(sink.collect())
        saved_path = folder / "cam" / "2026-10-23" / "120000-2000.mkv"
        assert saved_path.is_file() and not piece.exists()
        monkeypatch.setattr(recorder_api, "parse_mkv", lambda *_a: (_ for _ in ()).throw(AssertionError("ожидался хит LRU-кэша")))
        assert asyncio.run(recorder_api.keyframe_before(recorder, saved_path, 1.5)) == pytest.approx(1.0, abs=0.05)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
