"""Тесты автономного нативного SIMD-ускорителя нейросетей и детектора движения."""

from __future__ import annotations

import ctypes
import logging
import platform
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mega_home.core import face, motion_detector, native_nn, nn, person

CORE_DIR = Path(native_nn.__file__).resolve().parent


def _inspect_elf64(path: Path) -> tuple[int, list[str], list[str]]:
    data = path.read_bytes()
    assert data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1
    e_machine = struct.unpack_from("<H", data, 18)[0]
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    sections = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    needed: list[str] = []
    undef: list[str] = []
    for _, sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        str_off, str_sz = sections[sh_link][2], sections[sh_link][3]
        strtab = data[str_off : str_off + str_sz]
        if sh_type == 6:
            step = sh_entsize or 16
            for pos in range(sh_offset, sh_offset + sh_size, step):
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == 0:
                    break
                if d_tag == 1:
                    end = strtab.find(b"\x00", d_val)
                    needed.append(strtab[d_val : None if end < 0 else end].decode("utf-8", "replace"))
        elif sh_type == 11:
            step = sh_entsize or 24
            for pos in range(sh_offset, sh_offset + sh_size, step):
                st_name, _, _, st_shndx, _, _ = struct.unpack_from("<IBBHQQ", data, pos)
                if st_name and st_shndx == 0:
                    end = strtab.find(b"\x00", st_name)
                    name = strtab[st_name : None if end < 0 else end].decode("utf-8", "replace")
                    if name:
                        undef.append(name)
    return e_machine, needed, undef


@pytest.mark.parametrize(("filename", "expected_machine"), [("_megann_x86_64.so", 62), ("_megann_aarch64.so", 183)])
def test_библиотеки_elf_без_внешних_зависимостей(filename: str, expected_machine: int) -> None:
    so_path = CORE_DIR / filename
    assert so_path.is_file()
    assert so_path.stat().st_size < 128 * 1024
    machine, needed, undef = _inspect_elf64(so_path)
    assert machine == expected_machine
    assert needed == []
    assert undef == []


def test_нативные_сети_совпадают_с_numpy_на_всех_моделях() -> None:
    eng = native_nn.get_engine()
    assert eng is not None
    rng = np.random.default_rng(42)
    flags_list = [eng.cpu_flags, 0] if eng.cpu_flags != 0 else [0]

    yolox_graph = nn._read_graph(np, person.MODEL)
    yolox_ref = {k: v for k, v in yolox_graph.items() if k != "_native"}
    for w, h in (person.VARIANTS["accurate"], person.VARIANTS["fast"]):
        x = rng.uniform(0.0, 255.0, size=(3, h, w)).astype(np.float32)
        expected = nn.run_graph(np, yolox_ref, x)
        for flags in flags_list:
            got = native_nn.run_graph(np, yolox_graph["_native"], x, cpu_flags=flags)
            assert len(got) == len(expected)
            for a, b in zip(got, expected):
                assert a.shape == b.shape
                assert np.allclose(a, b, atol=5e-4, rtol=1e-4)

    det_graph = nn._read_graph(np, face.DET_MODEL)
    det_ref = {k: v for k, v in det_graph.items() if k != "_native"}
    for w, h in ((640, 384), (384, 640)):
        x = rng.uniform(0.0, 255.0, size=(3, h, w)).astype(np.float32)
        expected = nn.run_graph(np, det_ref, x)
        for flags in flags_list:
            got = native_nn.run_graph(np, det_graph["_native"], x, cpu_flags=flags)
            assert len(got) == len(expected)
            for a, b in zip(got, expected):
                assert a.shape == b.shape
                assert np.allclose(a, b, atol=5e-4, rtol=1e-4)

    rec_graph = nn._read_graph(np, face.REC_MODEL)
    rec_ref = {k: v for k, v in rec_graph.items() if k != "_native"}
    x_rec = rng.uniform(-1.0, 1.0, size=(3, 112, 112)).astype(np.float32)
    expected_rec = nn.run_graph(np, rec_ref, x_rec)
    for flags in flags_list:
        got_rec = native_nn.run_graph(np, rec_graph["_native"], x_rec, cpu_flags=flags)
        assert len(got_rec) == 1
        assert got_rec[0].shape == (512,)
        assert np.allclose(got_rec[0], expected_rec[0], atol=5e-4, rtol=1e-4)
        cos = float(np.dot(got_rec[0], expected_rec[0]) / (np.linalg.norm(got_rec[0]) * np.linalg.norm(expected_rec[0])))
        assert cos > 0.99999


def test_нативный_letterbox_совпадает_с_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    for h_px, w_px, mw, mh in ((360, 640, 320, 192), (180, 320, 256, 160), (240, 240, 320, 192)):
        rgb = rng.integers(0, 256, size=(h_px, w_px, 3), dtype=np.uint8)
        native_out, sc_nat, px_nat, py_nat = person._prepare_input(np, rgb, w_px, h_px, False, mw, mh)
        with monkeypatch.context() as m:
            m.setattr(native_nn, "get_engine", lambda: None)
            ref_out, sc_ref, px_ref, py_ref = person._prepare_input(np, rgb, w_px, h_px, False, mw, mh)
        assert (sc_nat, px_nat, py_nat) == (sc_ref, px_ref, py_ref)
        assert native_out.shape == ref_out.shape == (3, mh, mw)
        assert np.allclose(native_out, ref_out, atol=1e-5)


@pytest.mark.parametrize("need_boxes", [True, False])
def test_нативный_детектор_движения_эквивалентен_numpy(monkeypatch: pytest.MonkeyPatch, need_boxes: bool) -> None:
    rng = np.random.default_rng(123)
    base = rng.integers(60, 160, size=(motion_detector.HEIGHT, motion_detector.WIDTH), dtype=np.uint8)
    mask_poly = [[[0.0, 0.0], [0.25, 0.0], [0.25, 1.0], [0.0, 1.0]]]

    nat = motion_detector.Detector(np, mask=mask_poly, need_boxes=need_boxes)
    assert nat._native is not None
    monkeypatch.setattr(motion_detector.native_nn, "create_motion", lambda *a: None)
    ref = motion_detector.Detector(np, mask=mask_poly, need_boxes=need_boxes)
    assert ref._native is None

    prev_raw = base.tobytes()
    for step in range(150):
        if step in (12, 13, 70):
            raw = prev_raw
        elif step == 40:
            raw = np.full_like(base, 255).tobytes()
        else:
            noise = rng.integers(-1, 2, size=base.shape, dtype=np.int16)
            frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            if 55 <= step < 85:
                frame[20:52, 90:122] = np.clip(frame[20:52, 90:122].astype(np.int16) + 95, 0, 255).astype(np.uint8)
            if 65 <= step < 80:
                frame[56:80, 130:158] = np.clip(frame[56:80, 130:158].astype(np.int16) - 55, 0, 255).astype(np.uint8)
            raw = frame.tobytes()
            prev_raw = raw

        s_nat = nat.detect(raw)
        s_ref = ref.detect(raw)
        if s_ref is None:
            assert s_nat is None
            continue
        assert s_nat is not None
        assert abs(s_nat - s_ref) < 1e-5
        assert nat.calibrating == ref.calibrating
        assert nat.box == ref.box
        assert nat.boxes == ref.boxes

    with pytest.raises(ValueError):
        nat.detect(b"\x00" * 100)


def test_параллельный_запуск_сетей_в_пуле_потоков() -> None:
    rng = np.random.default_rng(99)
    yolox_graph = nn._read_graph(np, person.MODEL)
    det_graph = nn._read_graph(np, face.DET_MODEL)
    rec_graph = nn._read_graph(np, face.REC_MODEL)
    jobs: list[tuple[dict[str, Any], Any, list[Any]]] = []
    for graph, shape, lo, hi in (
        (yolox_graph, (3, 192, 320), 0.0, 255.0),
        (yolox_graph, (3, 160, 256), 0.0, 255.0),
        (det_graph, (3, 384, 640), 0.0, 255.0),
        (det_graph, (3, 640, 384), 0.0, 255.0),
        (rec_graph, (3, 112, 112), -1.0, 1.0),
    ):
        ref = {k: v for k, v in graph.items() if k != "_native"}
        x = rng.uniform(lo, hi, size=shape).astype(np.float32)
        jobs.append((graph, x, nn.run_graph(np, ref, x)))

    def _worker(idx: int) -> None:
        graph, x, expected = jobs[idx % len(jobs)]
        got = nn.run_graph(np, graph, x)
        for a, b in zip(got, expected):
            assert a.shape == b.shape
            assert np.allclose(a, b, atol=5e-4, rtol=1e-4)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in [pool.submit(_worker, idx) for idx in range(24)]:
            fut.result()


def _reset_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_nn, "_engine", None)
    monkeypatch.setattr(native_nn, "_engine_done", False)


def test_откат_noexec_и_проверки_среды(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    real_cdll = ctypes.CDLL
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))

    _reset_engine(monkeypatch)
    seen_paths: list[str] = []

    def _noexec_core(path: str, *args: Any, **kwargs: Any) -> Any:
        seen_paths.append(path)
        if str(CORE_DIR) in str(path):
            raise OSError("failed to map segment from shared object: Operation not permitted")
        return real_cdll(path, *args, **kwargs)

    monkeypatch.setattr(ctypes, "CDLL", _noexec_core)
    eng = native_nn.get_engine()
    assert eng is not None
    copied = list(tmp_path.glob("_megann_*.so"))
    assert len(copied) == 1
    assert str(copied[0]) in seen_paths
    rec_graph = nn._read_graph(np, face.REC_MODEL)
    out = native_nn.run_graph(np, rec_graph["_native"], np.zeros((3, 112, 112), dtype=np.float32))
    assert out[0].shape == (512,)

    _reset_engine(monkeypatch)
    caplog.clear()

    def _always_fail(path: str, *args: Any, **kwargs: Any) -> Any:
        if "_megann_" in str(path):
            raise OSError("blocked")
        return real_cdll(path, *args, **kwargs)

    monkeypatch.setattr(ctypes, "CDLL", _always_fail)
    with caplog.at_level(logging.WARNING):
        assert native_nn.get_engine() is None
    assert native_nn.get_engine() is None
    warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING and "нативный движок" in rec.message]
    assert len(warnings) == 1
    assert native_nn.compile_graph(np, rec_graph) is None

    with monkeypatch.context() as m:
        _reset_engine(m)
        m.setattr(struct, "calcsize", lambda fmt: 4)
        assert native_nn.get_engine() is None

    with monkeypatch.context() as m:
        _reset_engine(m)
        m.setattr(platform, "machine", lambda: "mips64")
        assert native_nn.get_engine() is None
