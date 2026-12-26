"""Тесты автономного нативного SIMD-ускорителя нейросетей и детектора движения."""

from __future__ import annotations

import ctypes
import logging
import platform
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from video_engine import face, motion_detector, native_nn, nn, person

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
        if sh_type == 6:
            str_off, str_sz = sections[sh_link][2], sections[sh_link][3]
            strtab = data[str_off : str_off + str_sz]
            step = sh_entsize or 16
            for pos in range(sh_offset, sh_offset + sh_size, step):
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == 0:
                    break
                if d_tag == 1:
                    end = strtab.find(b"\x00", d_val)
                    needed.append(strtab[d_val : None if end < 0 else end].decode("utf-8", "replace"))
        elif sh_type == 11:
            str_off, str_sz = sections[sh_link][2], sections[sh_link][3]
            strtab = data[str_off : str_off + str_sz]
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
    # Планка размера: включает SSE2/AVX2/AVX-VNNI/AVX512-VNNI и NEON/ARMv8.2-sdot без внешних библиотек.
    assert so_path.stat().st_size < 224 * 1024
    machine, needed, undef = _inspect_elf64(so_path)
    assert machine == expected_machine
    assert needed == []
    assert undef == []


def _cos_sim(a: Any, b: Any) -> float:
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(np.dot(fa, fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))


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
                if flags == 0:
                    assert np.allclose(a, b, atol=5e-4, rtol=1e-4)
                else:
                    assert _cos_sim(a, b) > 0.995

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
                if flags == 0:
                    assert np.allclose(a, b, atol=5e-4, rtol=1e-4)
                else:
                    assert _cos_sim(a, b) > 0.995

    rec_graph = nn._read_graph(np, face.REC_MODEL)
    rec_ref = {k: v for k, v in rec_graph.items() if k != "_native"}
    x_rec = rng.uniform(-1.0, 1.0, size=(3, 112, 112)).astype(np.float32)
    expected_rec = nn.run_graph(np, rec_ref, x_rec)
    for flags in flags_list:
        got_rec = native_nn.run_graph(np, rec_graph["_native"], x_rec, cpu_flags=flags)
        assert len(got_rec) == 1
        assert got_rec[0].shape == (512,)
        cos = _cos_sim(got_rec[0], expected_rec[0])
        if flags == 0:
            assert np.allclose(got_rec[0], expected_rec[0], atol=5e-4, rtol=1e-4)
            assert cos > 0.99999
        else:
            assert cos > 0.985


@pytest.mark.parametrize("act", ["none", "relu", "relu6", "silu", "prelu"])
def test_int8_свёртка_с_некратными_размерами_и_всеми_активациями(act: str) -> None:
    rng = np.random.default_rng(17)
    # Некратные K=67 и HW=13*17=221 проверяют все хвостовые ветки упаковки и записи.
    w0 = rng.normal(0.0, 0.2, size=(67, 3)).astype(np.float32)
    w1 = rng.normal(0.0, 0.15, size=(68, 67)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(68, 1, 1)).astype(np.float32)
    w2 = rng.normal(0.0, 0.2, size=(4, 68)).astype(np.float32)
    ops: list[dict[str, Any]] = [
        {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": w0},
        {"op": "relu", "in": [1], "out": 2},
        {"op": "conv", "in": [2], "out": 3, "s": 1, "p": [0, 0, 0, 0], "w1": w1, "bias": b1},
    ]
    if act != "none":
        act_op: dict[str, Any] = {"op": act, "in": [3], "out": 4}
        if act == "prelu":
            act_op["w"] = rng.uniform(0.05, 0.3, size=(68, 1, 1)).astype(np.float32)
        ops.append(act_op)
        ops.append({"op": "conv", "in": [4], "out": 5, "s": 1, "p": [0, 0, 0, 0], "w1": w2})
        out_id = 5
    else:
        ops.append({"op": "conv", "in": [3], "out": 4, "s": 1, "p": [0, 0, 0, 0], "w1": w2})
        out_id = 4
    graph = {"ops": ops, "outputs": [out_id]}
    plan = native_nn.compile_graph(np, graph)
    assert plan is not None
    assert plan["c_ops"][1].wq is not None
    x = rng.normal(size=(3, 13, 17)).astype(np.float32)
    ref = nn.run_graph(np, graph, x)[0]
    got_fp = native_nn.run_graph(np, plan, x, cpu_flags=0)[0]
    got_i8 = native_nn.run_graph(np, plan, x)[0]
    assert np.allclose(got_fp, ref, atol=1e-4, rtol=1e-4)
    assert _cos_sim(got_i8, ref) > 0.995


def test_нативный_letterbox_совпадает_с_numpy_включая_полуцелое_округление(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    for h_px, w_px, mw, mh in ((360, 640, 320, 192), (384, 637, 320, 192), (180, 320, 256, 160), (240, 240, 320, 192)):
        rgb = rng.integers(0, 256, size=(h_px, w_px, 3), dtype=np.uint8)
        native_out, sc_nat, px_nat, py_nat = person._prepare_input(np, rgb, w_px, h_px, False, mw, mh)
        with monkeypatch.context() as m:
            m.setattr(native_nn, "get_engine", lambda: None)
            ref_out, sc_ref, px_ref, py_ref = person._prepare_input(np, rgb, w_px, h_px, False, mw, mh)
        assert (sc_nat, px_nat, py_nat) == (sc_ref, px_ref, py_ref)
        assert native_out.shape == ref_out.shape == (3, mh, mw)
        assert np.allclose(native_out, ref_out, atol=1e-2)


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


def test_нативный_детектор_движения_сохраняет_стабильный_порядок_равных_областей(monkeypatch: pytest.MonkeyPatch) -> None:
    nat = motion_detector.Detector(np, need_boxes=True)
    monkeypatch.setattr(motion_detector.native_nn, "create_motion", lambda *a: None)
    ref = motion_detector.Detector(np, need_boxes=True)
    calm = np.full((motion_detector.HEIGHT, motion_detector.WIDTH), 130, dtype=np.uint8)
    calm[:8, :] = 20
    calm[-8:, :] = 240
    for step in range(25):
        frame = calm.copy()
        frame[80, 80] = 130 + (step % 2)
        raw = frame.tobytes()
        nat.detect(raw)
        ref.detect(raw)

    for val in (230, 30, 230):
        frame = calm.copy()
        for r0, c0 in ((16, 32), (16, 128), (48, 32)):
            frame[r0 : r0 + 12, c0 : c0 + 12] = val
        frame[48:76, 112:140] = val
        raw = frame.tobytes()
        nat.detect(raw)
        ref.detect(raw)
        assert nat.boxes == ref.boxes
    assert nat.boxes == [(104, 40, 152, 88), (24, 8, 56, 40), (120, 8, 152, 40)]


def test_пул_арен_и_параллельный_запуск_не_копят_тяжёлые_буферы() -> None:
    eng = native_nn.get_engine()
    assert eng is not None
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
        jobs.append((graph, x, nn.run_graph(np, graph, x), nn.run_graph(np, ref, x)))

    def _worker(idx: int) -> None:
        graph, x, expected_nat, expected_fp = jobs[idx % len(jobs)]
        got = nn.run_graph(np, graph, x)
        for a, bn, bf in zip(got, expected_nat, expected_fp):
            assert a.shape == bn.shape == bf.shape
            assert np.allclose(a, bn, atol=1e-5, rtol=1e-5)
            assert _cos_sim(a, bf) > 0.99

    with ThreadPoolExecutor(max_workers=12) as pool:
        for fut in [pool.submit(_worker, idx) for idx in range(30)]:
            fut.result()

    assert len(eng._arenas) <= native_nn._MAX_POOLED_ARENAS
    assert all(int(buf.size) <= native_nn._MAX_POOLED_FLOATS for buf in eng._arenas)


def test_синтетический_граф_без_groups_и_высокие_id_и_защита_границ() -> None:
    rng = np.random.default_rng(11)
    w1 = rng.normal(size=(4, 3)).astype(np.float32)
    graph = {
        "ops": [
            {"op": "conv", "in": [0], "out": 605, "s": 1, "p": [0, 0, 0, 0], "w1": w1},
            {"op": "relu", "in": [605], "out": 612},
        ],
        "outputs": [612],
    }
    plan = native_nn.compile_graph(np, graph)
    assert plan is not None
    graph["_native"] = plan
    x = rng.normal(size=(3, 16, 16)).astype(np.float32)
    got = nn.run_graph(np, graph, x)[0]
    ref = nn.run_graph(np, {k: v for k, v in graph.items() if k != "_native"}, x)[0]
    assert np.allclose(got, ref, atol=1e-5)

    yolox_plan = nn._read_graph(np, person.MODEL)["_native"]
    with pytest.raises(RuntimeError):
        native_nn.run_graph(np, yolox_plan, np.zeros((4, 192, 320), dtype=np.float32))
    with pytest.raises(RuntimeError):
        native_nn.run_graph(np, yolox_plan, np.zeros((3, 2, 2), dtype=np.float32))
    eng = native_nn.get_engine()
    assert eng is not None
    with pytest.raises(ValueError):
        eng.y_to_motion(np, np.zeros(100, dtype=np.uint8), 320, 180, 320)


def test_slice_и_avgpool_нативно_совпадают_с_numpy() -> None:
    rng = np.random.default_rng(42)
    graph = {
        "ops": [
            {"op": "slice", "in": [0], "out": 1, "c0": 0, "c1": 3},
            {"op": "slice", "in": [0], "out": 2, "c0": 3, "c1": 6},
            {"op": "avgpool", "in": [1], "out": 3, "k": 2, "s": 1, "p": [0, 0, 0, 0]},
            {"op": "avgpool", "in": [2], "out": 4, "k": 3, "s": 2, "p": [1, 1, 1, 1]},
        ],
        "outputs": [3, 4],
    }
    plan = native_nn.compile_graph(np, graph)
    assert plan is not None
    graph["_native"] = plan
    x = rng.normal(size=(6, 12, 16)).astype(np.float32)
    got = nn.run_graph(np, graph, x)
    ref = nn.run_graph(np, {k: v for k, v in graph.items() if k != "_native"}, x)
    assert [o.shape for o in got] == [(3, 11, 15), (3, 6, 8)]
    for a, b in zip(got, ref):
        assert np.allclose(a, b, atol=1e-5)


def _reset_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_nn, "_engine", None)
    monkeypatch.setattr(native_nn, "_engine_done", False)


def test_откат_noexec_и_проверки_среды(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    real_cdll = ctypes.CDLL
    noexec_dir = tmp_path / "exec_ok"
    blocked_dir = tmp_path / "exec_blocked"
    noexec_dir.mkdir()
    blocked_dir.mkdir()

    _reset_engine(monkeypatch)
    monkeypatch.setattr(native_nn, "_fallback_dirs", lambda: [noexec_dir])
    seen_paths: list[str] = []

    def _noexec_core(path: str, *args: Any, **kwargs: Any) -> Any:
        seen_paths.append(str(path))
        if str(CORE_DIR) in str(path):
            raise OSError("failed to map segment from shared object: Operation not permitted")
        return real_cdll(path, *args, **kwargs)

    monkeypatch.setattr(ctypes, "CDLL", _noexec_core)
    eng = native_nn.get_engine()
    assert eng is not None
    copied = list(noexec_dir.glob("_megann_*.so"))
    assert len(copied) == 1
    assert str(copied[0]) in seen_paths
    rec_graph = nn._read_graph(np, face.REC_MODEL)
    out = native_nn.run_graph(np, rec_graph["_native"], np.zeros((3, 112, 112), dtype=np.float32))
    assert out[0].shape == (512,)

    _reset_engine(monkeypatch)
    monkeypatch.setattr(native_nn, "_fallback_dirs", lambda: [blocked_dir])
    caplog.clear()

    def _always_fail(path: str, *args: Any, **kwargs: Any) -> Any:
        if "_megann_" in str(path):
            raise OSError("blocked")
        return real_cdll(path, *args, **kwargs)

    monkeypatch.setattr(ctypes, "CDLL", _always_fail)
    with caplog.at_level(logging.WARNING):
        assert native_nn.get_engine() is None
    assert native_nn.get_engine() is None
    assert list(blocked_dir.iterdir()) == []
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


def test_cha_и_winograd_без_паддинга_совпадают_с_numpy() -> None:
    rng = np.random.default_rng(77)
    # 1. ChannelAttention (OP_CHA)
    c, h, w = 48, 16, 12
    x = rng.standard_normal((c, h, w)).astype(np.float32)
    w_cha = rng.standard_normal((c, c)).astype(np.float32) * 0.1
    b_cha = rng.standard_normal((c,)).astype(np.float32) * 0.2
    g_cha = {"ops": [{"op": "cha", "in": [0], "out": 1, "w1": np.ascontiguousarray(w_cha), "bias": b_cha, "drop": ()}], "outputs": [1]}
    plan = native_nn.compile_graph(np, g_cha)
    assert plan is not None
    out_nat = native_nn.run_graph(np, plan, x)[0]
    out_ref = nn.run_graph(np, g_cha, x)[0]
    assert np.allclose(out_nat, out_ref, atol=1e-4)

    # 1b. Squeeze-and-Excitation 2-слойный с PReLU и HardSigmoid (OP_SE2, GhostFaceNet)
    cmid = 12
    w1 = rng.standard_normal((cmid, c)).astype(np.float32) * 0.15
    b1 = rng.standard_normal((cmid,)).astype(np.float32) * 0.1
    a1 = rng.uniform(0.05, 0.3, size=(cmid,)).astype(np.float32)
    w2 = rng.standard_normal((c, cmid)).astype(np.float32) * 0.15
    b2 = rng.standard_normal((c,)).astype(np.float32) * 0.1
    g_se2 = {
        "ops": [{
            "op": "se2", "in": [0], "out": 1, "hs_mul": 0.2, "hs_add": 0.5,
            "se1_w": np.ascontiguousarray(w1), "se1_b": b1, "se1_a": a1,
            "se2_w": np.ascontiguousarray(w2), "se2_b": b2, "drop": (),
        }],
        "outputs": [1],
    }
    plan_se2 = native_nn.compile_graph(np, g_se2)
    assert plan_se2 is not None and plan_se2["c_ops"][0].op == 15
    assert np.allclose(native_nn.run_graph(np, plan_se2, x)[0], nn.run_graph(np, g_se2, x)[0], atol=1e-4)

    # 2. Winograd F(2x2, 3x3) с pad=0 (используется в OCR номеров)
    x2 = rng.standard_normal((32, 31, 63)).astype(np.float32)
    w2 = rng.standard_normal((48, 32 * 9)).astype(np.float32) * 0.08
    b2 = rng.standard_normal((48, 1, 1)).astype(np.float32) * 0.1
    g_wino = {
        "ops": [
            {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "g": 1, "w2": np.ascontiguousarray(w2), "k": (3, 3), "bias": b2, "drop": ()},
            {"op": "relu", "in": [1], "out": 2, "drop": (1,)},
        ],
        "outputs": [2],
        "cct": {},
    }
    plan2 = native_nn.compile_graph(np, g_wino)
    assert plan2 is not None and plan2["c_ops"][0].op == 12
    out_nat2 = native_nn.run_graph(np, plan2, x2)[0]
    out_ref2 = nn.run_graph(np, g_wino, x2)[0]
    assert out_nat2.shape == out_ref2.shape == (48, 29, 61)
    assert np.allclose(out_nat2, out_ref2, atol=1e-4)


def test_depthwise_5x5_и_3x3_без_паддинга_совпадают_с_numpy() -> None:
    rng = np.random.default_rng(88)
    # DW 5x5 s1 p2 + SiLU (слои RTMPose-t)
    w5 = rng.normal(0.0, 0.2, size=(24, 1, 25)).astype(np.float32)
    b5 = rng.normal(0.0, 0.1, size=(24, 1, 1)).astype(np.float32)
    g5 = {
        "ops": [
            {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [2, 2, 2, 2], "g": 24, "dw": w5, "dk": (5, 5), "bias": b5, "drop": ()},
            {"op": "silu", "in": [1], "out": 2, "drop": (1,)},
        ],
        "outputs": [2],
    }
    p5 = native_nn.compile_graph(np, g5)
    assert p5 is not None
    x5 = rng.standard_normal((24, 32, 24)).astype(np.float32)
    assert np.allclose(native_nn.run_graph(np, p5, x5)[0], nn.run_graph(np, g5, x5)[0], atol=1e-4, rtol=1e-4)

    # DW 3x3 s2 p0 и p=(0,0,1,1) + MaxPool 2x2 s1 p=(0,0,1,1) (слои OCR номеров)
    w3 = rng.normal(0.0, 0.2, size=(32, 1, 9)).astype(np.float32)
    b3 = rng.normal(0.0, 0.1, size=(32, 1, 1)).astype(np.float32)
    for pad, shp in (([0, 0, 0, 0], (32, 31, 63)), ([0, 0, 1, 1], (32, 62, 126))):
        g3 = {
            "ops": [
                {"op": "conv", "in": [0], "out": 1, "s": 2, "p": pad, "g": 32, "dw": w3, "dk": (3, 3), "bias": b3, "drop": ()},
                {"op": "maxpool", "in": [1], "out": 2, "k": 2, "s": 1, "p": [0, 0, 1, 1]},
            ],
            "outputs": [2],
        }
        p3 = native_nn.compile_graph(np, g3)
        assert p3 is not None
        x3 = rng.standard_normal(shp).astype(np.float32)
        assert np.allclose(native_nn.run_graph(np, p3, x3)[0], nn.run_graph(np, g3, x3)[0], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("act", ["none", "relu", "silu"])
def test_слияние_concat_shuffle2_и_zerocopy_slice_совпадают_с_numpy(act: str) -> None:
    rng = np.random.default_rng(101)
    # Паттерн ShuffleNet/pose_fast: zero-copy slice + concat+shuffle2 + zero-copy flatten + add.
    w0 = rng.normal(0.0, 0.2, size=(64, 3)).astype(np.float32)
    w1 = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    b1 = rng.normal(0.0, 0.1, size=(64, 1, 1)).astype(np.float32)
    w_br = rng.normal(0.0, 0.2, size=(32, 32)).astype(np.float32)
    ops: list[dict[str, Any]] = [
        {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": w0},
        {"op": "relu", "in": [1], "out": 2},
        {"op": "conv", "in": [2], "out": 3, "s": 1, "p": [0, 0, 0, 0], "w1": w1, "bias": b1},
        {"op": "add", "in": [2, 3], "out": 4},
    ]
    cur = 4
    if act != "none":
        ops.append({"op": act, "in": [4], "out": 5})
        cur = 5
    ops.extend([
        {"op": "slice", "in": [cur], "out": 6, "c0": 0, "c1": 32},
        {"op": "slice", "in": [cur], "out": 7, "c0": 32, "c1": 64},
        {"op": "conv", "in": [7], "out": 8, "s": 1, "p": [0, 0, 0, 0], "w1": w_br},
        {"op": "concat", "in": [6, 8], "out": 9},
        {"op": "shuffle2", "in": [9], "out": 10},
        {"op": "flatten", "in": [10], "out": 11},
        {"op": "fc", "in": [11], "out": 12, "wt": rng.normal(0.0, 0.05, size=(64 * 13 * 17, 8)).astype(np.float32)},
    ])
    graph = {"ops": ops, "outputs": [12]}
    plan = native_nn.compile_graph(np, graph)
    assert plan is not None
    # Оба slice и flatten должны разделять слот со входом (zero-copy), concat+shuffle2 сливаются в 1 оп.
    assert plan["c_ops"][3].out_slot == plan["c_ops"][3].in_slot[0]
    assert plan["c_ops"][4].out_slot == plan["c_ops"][4].in_slot[0]
    assert plan["c_ops"][6].op == 14 and plan["c_ops"][6].n_in == 2
    assert plan["c_ops"][7].out_slot == plan["c_ops"][7].in_slot[0]

    x = rng.standard_normal((3, 13, 17)).astype(np.float32)
    ref = nn.run_graph(np, graph, x)[0]
    got_fp = native_nn.run_graph(np, plan, x, cpu_flags=0)[0]
    got_i8 = native_nn.run_graph(np, plan, x)[0]
    assert np.allclose(got_fp, ref, atol=2e-4, rtol=1e-4)
    assert _cos_sim(got_i8, ref) > 0.995


@pytest.mark.parametrize(("stride", "h", "w"), [(1, 11, 12), (1, 9, 19), (1, 7, 35), (2, 16, 24), (2, 17, 37), (2, 16, 48)])
def test_int8_свёртка_3x3_p1_разные_ширины_и_шаги_совпадают_с_numpy(stride: int, h: int, w: int) -> None:
    rng = np.random.default_rng(131 + stride * 10 + w)
    # Проверяем однострочные края (ow>=16) и многострочную упаковку (ow<16, некратное ow) для прямого 3x3 int8.
    w0 = rng.normal(0.0, 0.2, size=(16, 3)).astype(np.float32)
    w3 = rng.normal(0.0, 0.15, size=(32, 16 * 9)).astype(np.float32)
    b3 = rng.normal(0.0, 0.1, size=(32, 1, 1)).astype(np.float32)
    w_out = rng.normal(0.0, 0.2, size=(4, 32)).astype(np.float32)
    graph = {
        "ops": [
            {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": w0},
            {"op": "relu", "in": [1], "out": 2},
            {"op": "conv", "in": [2], "out": 3, "s": stride, "p": [1, 1, 1, 1], "g": 1, "w2": w3, "k": (3, 3), "bias": b3},
            {"op": "silu", "in": [3], "out": 4},
            {"op": "conv", "in": [4], "out": 5, "s": 1, "p": [0, 0, 0, 0], "w1": w_out},
        ],
        "outputs": [5],
    }
    plan = native_nn.compile_graph(np, graph)
    assert plan is not None and plan["c_ops"][1].wq is not None
    x = rng.normal(size=(3, h, w)).astype(np.float32)
    ref = nn.run_graph(np, graph, x)[0]
    got_fp = native_nn.run_graph(np, plan, x, cpu_flags=0)[0]
    got_i8 = native_nn.run_graph(np, plan, x)[0]
    assert np.allclose(got_fp, ref, atol=2e-4, rtol=1e-4)
    assert _cos_sim(got_i8, ref) > 0.995


def test_simcc_отключает_int8_на_финальных_1x1_слоях_стадии_4() -> None:
    from video_engine import pose

    g = nn._read_graph(np, pose.MODEL)
    plan = g.get("_native")
    assert plan is not None and "simcc" in g
    c_ops = plan["c_ops"]
    n_ops = plan["n_ops"]
    # Находим последний maxpool (SPP стадии 4) в скомпилированном плане.
    last_pool = max(i for i in range(n_ops) if c_ops[i].op == 3)
    tail_1x1 = [i for i in range(last_pool + 1, n_ops) if c_ops[i].op == 1 and c_ops[i].kh == 1 and c_ops[i].kw == 1]
    early_1x1 = [i for i in range(1, last_pool) if c_ops[i].op == 1 and c_ops[i].kh == 1 and c_ops[i].kw == 1 and c_ops[i].cout * c_ops[i].cin_g >= 1024]
    assert len(tail_1x1) >= 2
    assert all(not c_ops[i].wq for i in tail_1x1)
    assert any(bool(c_ops[i].wq) for i in early_1x1)
    rng = np.random.default_rng(31)
    x = rng.normal(0.0, 1.0, size=(3, 256, 192)).astype(np.float32)
    ref = nn.run_graph(np, {k: v for k, v in g.items() if k != "_native"}, x)[0]
    got_fp = native_nn.run_graph(np, plan, x, cpu_flags=0)[0]
    got = native_nn.run_graph(np, plan, x)[0]
    assert _cos_sim(got_fp, ref) > 0.99999
    assert _cos_sim(got, ref) > 0.985


def test_загруженный_граф_сбрасывает_ops_и_безопасен_на_крошечном_входе() -> None:
    g = nn.load_graph(np, person.MODEL)
    plan = g["_native"]
    assert g["ops"] == []
    assert plan.get("has_dropped_w") is True
    assert plan.get("min_hw") == (160, 256)
    # Крошечный вход меньше min_hw не должен падать с SIGSEGV.
    small = np.zeros((3, 32, 32), dtype=np.float32)
    outs = native_nn.run_graph(np, plan, small)
    assert len(outs) == plan["n_outs"]
    # Синтетический граф без source_path и со сброшенным w явно отказывает вместо SIGSEGV.
    rng = np.random.default_rng(7)
    synth = {
        "ops": [
            {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (64, 3)).astype(np.float32)},
            {"op": "conv", "in": [1], "out": 2, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.1, (64, 64)).astype(np.float32)},
            {"op": "conv", "in": [2], "out": 3, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (4, 64)).astype(np.float32)},
        ],
        "outputs": [3],
    }
    eng = native_nn.get_engine()
    assert eng is not None
    splan = native_nn.build_plan(np, synth, arm_sdot=bool(eng.cpu_flags & 4), cpu_flags=eng.cpu_flags, min_hw=(16, 16), max_hw=(16, 16))
    assert splan is not None and splan["has_dropped_w"] is True
    with pytest.raises(RuntimeError):
        native_nn.run_graph(np, splan, np.zeros((3, 4, 4), dtype=np.float32))
    # А на нормальном входе совпадает с эталоном numpy.
    x_ok = rng.normal(size=(3, 16, 16)).astype(np.float32)
    assert _cos_sim(native_nn.run_graph(np, splan, x_ok)[0], nn.run_graph(np, synth, x_ok)[0]) > 0.995


def test_arm80_пропускает_мёртвые_wq_и_отключает_winograd_pad1_но_оставляет_pad0(monkeypatch: pytest.MonkeyPatch) -> None:
    from video_engine import native_graph

    monkeypatch.setattr(native_graph, "_IS_ARM64", True)
    rng = np.random.default_rng(19)
    # 1) K=32 < 64: на ARMv8.0-A (cpu_flags=2) wq не упаковывается.
    g_small_k = {
        "ops": [
            {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (32, 3)).astype(np.float32)},
            {"op": "conv", "in": [1], "out": 2, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.1, (32, 32)).astype(np.float32)},
            {"op": "conv", "in": [2], "out": 3, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (4, 32)).astype(np.float32)},
        ],
        "outputs": [3],
    }
    p_sk = native_graph.build_plan(np, g_small_k, arm_sdot=False, cpu_flags=2, min_hw=(16, 16), max_hw=(16, 16))
    assert p_sk is not None and not p_sk["c_ops"][1].wq and not p_sk["has_dropped_w"]

    # 2) N=16 < 32 при K=64 >= 64: на ARMv8.0-A wq тоже мёртв.
    g_small_n = {
        "ops": [
            {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (64, 3)).astype(np.float32)},
            {"op": "conv", "in": [1], "out": 2, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.1, (64, 64)).astype(np.float32)},
            {"op": "conv", "in": [2], "out": 3, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (4, 64)).astype(np.float32)},
        ],
        "outputs": [3],
    }
    p_sn = native_graph.build_plan(np, g_small_n, arm_sdot=False, cpu_flags=2, min_hw=(4, 4), max_hw=(4, 4))
    assert p_sn is not None and not p_sn["c_ops"][1].wq and not p_sn["has_dropped_w"]

    # 3) Winograd pad=1 → int8 (op=1, wq!=0, w сброшен), Winograd pad=0 → остаётся op=12.
    w3 = rng.normal(0.0, 0.1, (48, 48 * 9)).astype(np.float32)
    for pad, expect_op in (([1, 1, 1, 1], 1), ([0, 0, 0, 0], 12)):
        g_w = {
            "ops": [
                {"op": "conv", "in": [0], "out": 1, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (48, 3)).astype(np.float32)},
                {"op": "conv", "in": [1], "out": 2, "s": 1, "p": pad, "g": 1, "w2": w3, "k": (3, 3)},
                {"op": "conv", "in": [2], "out": 3, "s": 1, "p": [0, 0, 0, 0], "w1": rng.normal(0.0, 0.2, (4, 48)).astype(np.float32)},
            ],
            "outputs": [3],
        }
        pw = native_graph.build_plan(np, g_w, arm_sdot=False, cpu_flags=2, min_hw=(16, 16), max_hw=(16, 16))
        assert pw is not None and pw["c_ops"][1].op == expect_op
        if expect_op == 1:
            assert bool(pw["c_ops"][1].wq) and pw["has_dropped_w"] is True
        else:
            assert not pw["c_ops"][1].wq and pw["has_dropped_w"] is False
