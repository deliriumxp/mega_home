"""Компиляция графа нейросети в плоский массив дескрипторов для нативного исполнителя."""

from __future__ import annotations

import ctypes
import heapq
import platform
from collections import Counter
from typing import Any

_IS_ARM64 = platform.machine().lower() in ("aarch64", "arm64")
_DUMMY_W: Any = None


def _dummy_w_ptr(np: Any) -> int:
    """Ненулевой 4-байтный указатель для проверки `!op->w` в `megann.c`, когда слой гарантированно идёт в int8."""
    global _DUMMY_W
    if _DUMMY_W is None:
        _DUMMY_W = np.zeros(1, dtype=np.float32)
    return int(_DUMMY_W.ctypes.data)


def _i8_min_n(cout: int, k_cols: int, cpu_flags: int | None, arm_sdot: bool) -> int | None:
    """Зеркало `can_use_i8` из `native/megann.c`: минимальный `N = oh * ow` или `None`, если int8 недоступен."""
    if cpu_flags is None or (cout & 3):
        return None
    if _IS_ARM64:
        if arm_sdot or (cpu_flags & 4):
            return 16
        return 32 if (cpu_flags & 2) and cout >= 16 and k_cols >= 64 else None
    if cpu_flags & (4 | 8):
        return 16
    return 96 if (cpu_flags & 1) and cout >= 32 and k_cols >= 64 else None


def _infer_hw(op_name: str, item: dict[str, Any], t_hw: dict[int, tuple[int, int]]) -> tuple[int, int] | None:
    src = t_hw.get(item["in"][0])
    if src is None:
        return None
    ih, iw = src
    if op_name == "conv":
        if "w1" in item:
            kh, kw = 1, 1
        elif "w2" in item:
            kh, kw = int(item["k"][0]), int(item["k"][1])
        elif "dw" in item:
            kh, kw = (int(item["dk"][0]), int(item["dk"][1])) if "dk" in item else (int(item["dw"].shape[1]), int(item["dw"].shape[2]))
        else:
            kh, kw = int(item["gk"][2]), int(item["gk"][3])
        s = int(item["s"])
        pt, pl, pb, pr = [int(v) for v in item["p"]]
        sh, sw = ih + pt + pb, iw + pl + pr
        return ((sh - kh) // s + 1, (sw - kw) // s + 1) if sh >= kh and sw >= kw and s > 0 else None
    if op_name == "focus":
        return (ih // 2, iw // 2) if ih >= 2 and iw >= 2 else None
    if op_name in ("maxpool", "avgpool"):
        k, s = int(item.get("k", 2)), int(item["s"])
        pt, pl, pb, pr = [int(v) for v in (item.get("p") or (0, 0, 0, 0))]
        sh, sw = ih + pt + pb, iw + pl + pr
        return ((sh - k) // s + 1, (sw - k) // s + 1) if sh >= k and sw >= k and s > 0 else None
    if op_name == "upsample2":
        return (ih * 2, iw * 2)
    if op_name in ("flatten", "fc"):
        return (1, 1)
    return (ih, iw)

_OP_CODES = {
    "conv": 1, "focus": 2, "maxpool": 3, "upsample2": 4,
    "add": 5, "concat": 6, "flatten": 7, "fc": 8, "act": 9,
    "slice": 10, "avgpool": 11, "conv_wino": 12, "cha": 13, "shuffle2": 14, "se2": 15,
}
_GRAPH_OPS = ("conv", "focus", "maxpool", "avgpool", "upsample2", "add", "concat", "flatten", "fc", "slice", "cha", "shuffle2", "se2")
_STANDALONE_ACTS = ("relu", "silu", "sigmoid", "prelu", "relu6")
_ACT_CODES = {"none": 0, "relu": 1, "silu": 2, "sigmoid": 3, "prelu": 4, "relu6": 5}


class MegaOp(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int32), ("act", ctypes.c_int32),
        ("in_tid", ctypes.c_int32 * 4), ("in_slot", ctypes.c_int32 * 4), ("n_in", ctypes.c_int32),
        ("out_tid", ctypes.c_int32), ("out_slot", ctypes.c_int32),
        ("kh", ctypes.c_int32), ("kw", ctypes.c_int32), ("stride", ctypes.c_int32),
        ("pt", ctypes.c_int32), ("pl", ctypes.c_int32), ("pb", ctypes.c_int32), ("pr", ctypes.c_int32),
        ("groups", ctypes.c_int32), ("cout", ctypes.c_int32), ("cin_g", ctypes.c_int32),
        ("has_bias", ctypes.c_int32), ("prelu_size", ctypes.c_int32),
        ("w", ctypes.c_void_p), ("b", ctypes.c_void_p), ("act_w", ctypes.c_void_p),
        ("wq", ctypes.c_void_p), ("wscale", ctypes.c_void_p), ("wsum_scaled", ctypes.c_void_p),
    ]


def _fuse_ops(orig_ops: list[dict[str, Any]], outputs: set[int]) -> list[dict[str, Any]]:
    use_cnt: Counter[int] = Counter(tid for item in orig_ops for tid in item["in"])
    fused: list[dict[str, Any]] = []
    i = 0
    while i < len(orig_ops):
        cur = dict(orig_ops[i])
        if (
            i + 1 < len(orig_ops)
            and cur["op"] == "concat"
            and len(cur.get("in") or ()) == 2
            and cur["out"] not in outputs
            and use_cnt[cur["out"]] == 1
            and orig_ops[i + 1]["op"] == "shuffle2"
            and orig_ops[i + 1]["in"][0] == cur["out"]
        ):
            cur["op"] = "shuffle2"
            cur["out"] = orig_ops[i + 1]["out"]
            i += 2
        elif (
            i + 1 < len(orig_ops)
            and cur["op"] in ("conv", "add")
            and orig_ops[i + 1]["op"] in _STANDALONE_ACTS
            and orig_ops[i + 1]["in"][0] == cur["out"]
            and cur["out"] not in outputs
            and use_cnt[cur["out"]] == 1
        ):
            nxt = orig_ops[i + 1]
            cur["act"] = nxt["op"]
            cur["out"] = nxt["out"]
            if nxt["op"] == "prelu":
                cur["act_w"] = nxt["w"]
            i += 2
        else:
            i += 1
        fused.append(cur)
    return fused


def _remap_tids(fused: list[dict[str, Any]], out_list: list[int]) -> list[int] | None:
    tid_map: dict[int, int] = {0: 0}
    for sidx, item in enumerate(fused):
        op_name = item["op"]
        if op_name not in _GRAPH_OPS and op_name not in _STANDALONE_ACTS:
            return None
        in_tids = item.get("in") or ()
        if not in_tids or len(in_tids) > 4 or (op_name == "add" and len(in_tids) != 2):
            return None
        orig_out = item["out"]
        if any(t not in tid_map for t in in_tids) or orig_out == 0 or orig_out in tid_map:
            return None
        new_out = sidx + 1
        tid_map[orig_out] = new_out
        item["in"] = [tid_map[t] for t in in_tids]
        item["out"] = new_out
    if any(t == 0 or t not in tid_map for t in out_list):
        return None
    return [tid_map[t] for t in out_list]


def _bind_vec(np: Any, raw: Any, keep_refs: list[Any]) -> tuple[int, int]:
    vec = np.ascontiguousarray(raw.reshape(-1), dtype=np.float32)
    keep_refs.append(vec)
    return int(vec.ctypes.data), int(vec.size)


def _pack_i8_weights(np: Any, cop: MegaOp, w2d: Any, keep_refs: list[Any], arm_sdot: bool = False) -> None:
    m_rows, k_cols = int(w2d.shape[0]), int(w2d.shape[1])
    wmax = np.maximum(np.max(np.abs(w2d), axis=1), 1e-8).astype(np.float32)
    wscale = np.ascontiguousarray(wmax / 127.0, dtype=np.float32)
    wq = np.clip(np.round(w2d / wscale[:, None]), -127, 127).astype(np.int8)
    wsum_scaled = np.ascontiguousarray(wq.astype(np.float32).sum(axis=1) * wscale, dtype=np.float32)
    if _IS_ARM64 and not arm_sdot:
        # Раскладка [M/4, K4/4, 4_k, 4_m] для микроядра 4x16 1K на ARMv8.0-A (Cortex-A53).
        k4 = (k_cols + 3) & ~3
        if k_cols == k4:
            wq_pad = wq
        else:
            wq_pad = np.zeros((m_rows, k4), dtype=np.int8)
            wq_pad[:, :k_cols] = wq
        wq_packed = np.ascontiguousarray(wq_pad.reshape(m_rows // 4, 4, k4 // 4, 4).transpose(0, 2, 3, 1))
    else:
        k8 = (k_cols + 7) & ~7
        if k_cols == k8:
            wq_pad = wq
        else:
            wq_pad = np.zeros((m_rows, k8), dtype=np.int8)
            wq_pad[:, :k_cols] = wq
        k_grp = 8 if _IS_ARM64 else 4
        wq_packed = np.ascontiguousarray(wq_pad.reshape(m_rows // 4, 4, k8 // k_grp, k_grp).transpose(0, 2, 1, 3))
    keep_refs.extend((wq_packed, wscale, wsum_scaled))
    cop.wq, cop.wscale, cop.wsum_scaled = wq_packed.ctypes.data, wscale.ctypes.data, wsum_scaled.ctypes.data


def _pack_conv(
    np: Any, cop: MegaOp, item: dict[str, Any], keep_refs: list[Any], allow_i8: bool,
    *, arm_sdot: bool = False, cpu_flags: int | None = None, min_out_n: int | None = None, max_out_n: int | None = None,
) -> bool:
    cop.stride = int(item["s"])
    cop.pt, cop.pl, cop.pb, cop.pr = [int(v) for v in item["p"]]
    w_i8 = None
    if "w1" in item:
        w = np.ascontiguousarray(item["w1"], dtype=np.float32)
        cop.groups, cop.kh, cop.kw = 1, 1, 1
        cop.cout, cop.cin_g = w.shape[0], w.shape[1]
        if allow_i8 and cop.stride == 1 and cop.pt == 0 and cop.pl == 0 and cop.pb == 0 and cop.pr == 0 and cop.cout >= 16 and (cop.cout % 4) == 0 and cop.cin_g >= 16 and cop.cout * cop.cin_g >= 1024:
            w_i8 = w
    elif "w2" in item:
        w = np.ascontiguousarray(item["w2"], dtype=np.float32)
        kh, kw = item["k"]
        cop.groups, cop.kh, cop.kw = 1, int(kh), int(kw)
        cop.cout, cop.cin_g = w.shape[0], w.shape[1] // (int(kh) * int(kw))
        # Winograd F(2x2, 3x3) выгоден при cin,cout >= 48 (или pad=0, cin >= 32, cout >= 48: 2.25x экономия MAC без потерь точности OCR).
        use_wino = (
            cop.kh == 3 and cop.kw == 3 and cop.stride == 1
            and cop.pt == cop.pl == cop.pb == cop.pr and cop.pt in (0, 1)
            and ((cop.cin_g >= 48 and cop.cout >= 48) or (cop.pt == 0 and cop.cin_g >= 32 and cop.cout >= 48))
        )
        # На ARMv8.0-A (Cortex-A53) прямое ядро 3×3 p=1 int8 быстрее Winograd и не раздувает веса в 16/9×; pad=0 оставляем.
        if (
            use_wino and cop.pt == 1 and allow_i8 and _IS_ARM64 and not arm_sdot
            and cop.cout >= 16 and (cop.cout % 4) == 0 and w.shape[1] >= 64 and cop.cout * w.shape[1] >= 1024
            and (max_out_n is None or max_out_n >= 32)
        ):
            use_wino = False
        if use_wino:
            g_mat = np.array(
                [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            w4 = w.reshape(cop.cout, cop.cin_g, 3, 3)
            # U[16, cout, cin] = G @ w @ G^T
            u = np.einsum("ai,ocik,bk->aboc", g_mat, w4, g_mat).reshape(16, cop.cout, cop.cin_g)
            w = np.ascontiguousarray(u, dtype=np.float32)
            cop.op = _OP_CODES["conv_wino"]
        elif allow_i8 and cop.cout >= 16 and (cop.cout % 4) == 0 and w.shape[1] >= 32 and cop.cout * w.shape[1] >= 1024:
            w_i8 = w
    elif "dw" in item:
        dw = item["dw"]
        if "dk" in item:
            kh, kw = item["dk"]
            w = np.ascontiguousarray(dw, dtype=np.float32)
        else:
            kh, kw = dw.shape[1], dw.shape[2]
            w = np.ascontiguousarray(dw.reshape(dw.shape[0], 1, kh * kw), dtype=np.float32)
        cop.groups, cop.kh, cop.kw = int(w.shape[0]), int(kh), int(kw)
        cop.cout, cop.cin_g = w.shape[0], 1
    else:
        w = np.ascontiguousarray(item["gw"], dtype=np.float32)
        g, cin_g, kh, kw = item["gk"]
        cop.kh, cop.kw, cop.groups = int(kh), int(kw), int(g)
        cop.cout, cop.cin_g = int(g) * w.shape[1], int(cin_g)
    dropped_w = False
    if w_i8 is not None:
        min_n = _i8_min_n(cop.cout, int(w_i8.shape[1]), cpu_flags, arm_sdot)
        if cpu_flags is None or (min_n is not None and (max_out_n is None or max_out_n >= min_n)):
            _pack_i8_weights(np, cop, w_i8, keep_refs, arm_sdot=arm_sdot)
            if min_n is not None and min_out_n is not None and min_out_n >= min_n:
                cop.w = _dummy_w_ptr(np)
                dropped_w = True
    if not dropped_w:
        keep_refs.append(w)
        cop.w = w.ctypes.data
    if "bias" in item:
        cop.b, _ = _bind_vec(np, item["bias"], keep_refs)
        cop.has_bias = 1
    return dropped_w


def _pack_op(
    np: Any, cop: MegaOp, op_name: str, item: dict[str, Any], keep_refs: list[Any], allow_i8: bool,
    *, arm_sdot: bool = False, cpu_flags: int | None = None, min_out_n: int | None = None, max_out_n: int | None = None,
) -> bool:
    if op_name in _STANDALONE_ACTS:
        cop.op, cop.act = _OP_CODES["act"], _ACT_CODES[op_name]
        if op_name == "prelu":
            cop.act_w, cop.prelu_size = _bind_vec(np, item["w"], keep_refs)
        return False
    cop.op = _OP_CODES[op_name]
    act_name = item.get("act", "none")
    cop.act = _ACT_CODES[act_name]
    if act_name == "prelu":
        cop.act_w, cop.prelu_size = _bind_vec(np, item["act_w"], keep_refs)
    if op_name == "conv":
        return _pack_conv(np, cop, item, keep_refs, allow_i8, arm_sdot=arm_sdot, cpu_flags=cpu_flags, min_out_n=min_out_n, max_out_n=max_out_n)
    elif op_name in ("maxpool", "avgpool"):
        cop.kh = cop.kw = int(item.get("k", 2))
        cop.stride = int(item["s"])
        cop.pt, cop.pl, cop.pb, cop.pr = [int(v) for v in (item.get("p") or (0, 0, 0, 0))]
    elif op_name == "slice":
        cop.kh, cop.kw = int(item["c0"]), int(item["c1"])
    elif op_name == "fc":
        w = np.ascontiguousarray(item["wt"].T, dtype=np.float32)
        keep_refs.append(w)
        cop.w, cop.cout, cop.cin_g = w.ctypes.data, w.shape[0], w.shape[1]
        if "bias" in item:
            cop.b, _ = _bind_vec(np, item["bias"], keep_refs)
            cop.has_bias = 1
    elif op_name == "cha":
        w = np.ascontiguousarray(item["w1"], dtype=np.float32)
        keep_refs.append(w)
        cop.w, cop.cout, cop.cin_g = w.ctypes.data, w.shape[0], w.shape[1]
        if "bias" in item:
            cop.b, _ = _bind_vec(np, item["bias"], keep_refs)
            cop.has_bias = 1
    elif op_name == "se2":
        w1 = np.ascontiguousarray(item["se1_w"], dtype=np.float32)
        w2 = np.ascontiguousarray(item["se2_w"], dtype=np.float32)
        keep_refs.extend((w1, w2))
        cop.w, cop.cout, cop.cin_g = w1.ctypes.data, w1.shape[0], w1.shape[1]
        cop.b, _ = _bind_vec(np, item["se1_b"], keep_refs)
        cop.has_bias = 1
        cop.act_w, cop.prelu_size = _bind_vec(np, item["se1_a"], keep_refs)
        cop.wscale = w2.ctypes.data
        cop.wsum_scaled, _ = _bind_vec(np, item["se2_b"], keep_refs)
        cop.groups = int(round(float(item.get("hs_mul", 0.2)) * 10000))
        cop.stride = int(round(float(item.get("hs_add", 0.5)) * 10000))
    return False


def build_plan(
    np: Any, graph: dict[str, Any], *,
    arm_sdot: bool = False,
    cpu_flags: int | None = None,
    min_hw: tuple[int, int] | None = None,
    max_hw: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    raw_outs = list(graph.get("outputs") or ())
    fused = _fuse_ops(graph["ops"], set(raw_outs))
    if not fused or len(fused) >= 1024 or not raw_outs:
        return None
    out_list = _remap_tids(fused, raw_outs)
    if out_list is None:
        return None
    outputs = set(out_list)
    last_use: dict[int, int] = {}
    for sidx, item in enumerate(fused):
        for tid in item["in"]:
            last_use[tid] = sidx
    for oid in outputs:
        last_use[oid] = len(fused)

    tid_to_slot: dict[int, int] = {0: -1}
    slot_last_use: dict[int, int] = {}
    is_1d: dict[int, bool] = {0: False}
    free_slots: list[int] = []
    next_slot = 0
    keep_refs: list[Any] = []
    c_ops = (MegaOp * len(fused))()
    t_hw_min: dict[int, tuple[int, int]] | None = {0: min_hw} if min_hw is not None else None
    t_hw_max: dict[int, tuple[int, int]] | None = {0: max_hw} if max_hw is not None else None
    has_dropped_w = False
    # В графах с головой SimCC финальные 1×1-свёртки после последнего сжатия/SPP идут на крошечной карте (8×6)
    # и наиболее чувствительны к 7-битному квантованию активаций на ARM — оставляем их в FP32.
    simcc_fp32_from = len(fused)
    if "simcc" in graph:
        last_down = max(
            (i for i, it in enumerate(fused) if it["op"] == "maxpool" or (it["op"] == "conv" and int(it.get("s") or 1) > 1)),
            default=-1,
        )
        if last_down >= 0:
            simcc_fp32_from = last_down + 1

    for sidx, item in enumerate(fused):
        op_name, in_tids, out_tid = item["op"], item["in"], item["out"]
        if op_name in ("flatten", "fc"):
            is_1d[out_tid] = True
        elif op_name in ("conv", "focus", "maxpool", "avgpool", "upsample2", "concat", "slice"):
            is_1d[out_tid] = False
        else:
            is_1d[out_tid] = is_1d[in_tids[0]]

        out_lu = last_use.get(out_tid, sidx)
        reused = -1
        # Zero-copy alias для slice и flatten: разделяем слот входа без memcpy, продлевая время жизни слота.
        if op_name in ("slice", "flatten") and in_tids[0] != 0 and out_tid not in outputs:
            reused = tid_to_slot[in_tids[0]]
        elif op_name in ("add", *_STANDALONE_ACTS, "cha", "se2"):
            for cand in in_tids:
                if cand != 0 and cand not in outputs:
                    cslot = tid_to_slot[cand]
                    if slot_last_use.get(cslot, -1) == sidx:
                        reused = cslot
                        break
        out_slot = reused if reused >= 0 else (heapq.heappop(free_slots) if free_slots else (next_slot := next_slot + 1) - 1)
        tid_to_slot[out_tid] = out_slot
        slot_last_use[out_slot] = max(slot_last_use.get(out_slot, -1), out_lu)
        freed_slots: set[int] = set()
        for cand in set(in_tids):
            if cand != 0:
                cslot = tid_to_slot[cand]
                if cslot != out_slot and cslot not in freed_slots and slot_last_use.get(cslot, -1) == sidx:
                    heapq.heappush(free_slots, cslot)
                    freed_slots.add(cslot)

        cop = c_ops[sidx]
        cop.n_in = len(in_tids)
        for k, tid in enumerate(in_tids):
            cop.in_tid[k], cop.in_slot[k] = tid, tid_to_slot[tid]
        cop.out_tid, cop.out_slot = out_tid, out_slot
        min_hw_out = _infer_hw(op_name, item, t_hw_min) if t_hw_min is not None else None
        max_hw_out = _infer_hw(op_name, item, t_hw_max) if t_hw_max is not None else None
        if t_hw_min is not None and min_hw_out is not None:
            t_hw_min[out_tid] = min_hw_out
        if t_hw_max is not None and max_hw_out is not None:
            t_hw_max[out_tid] = max_hw_out
        is_simcc_tail_1x1 = sidx >= simcc_fp32_from and op_name == "conv" and "w1" in item
        if _pack_op(
            np, cop, op_name, item, keep_refs,
            allow_i8=(in_tids[0] != 0 and out_tid not in outputs and ("cct" not in graph or bool(graph["cct"].get("i8"))) and not is_simcc_tail_1x1),
            arm_sdot=arm_sdot,
            cpu_flags=cpu_flags,
            min_out_n=(min_hw_out[0] * min_hw_out[1]) if min_hw_out is not None else None,
            max_out_n=(max_hw_out[0] * max_hw_out[1]) if max_hw_out is not None else None,
        ):
            has_dropped_w = True

    if next_slot > 64:
        return None
    n_outs = len(out_list)
    return {
        "c_ops": c_ops,
        "n_ops": len(fused),
        "c_out_tids": (ctypes.c_int32 * n_outs)(*out_list),
        "c_out_slots": (ctypes.c_int32 * n_outs)(*(tid_to_slot[t] for t in out_list)),
        "out_is_1d": tuple(is_1d[t] for t in out_list),
        "n_outs": n_outs,
        "n_slots": next_slot,
        "arm_sdot": arm_sdot,
        "cpu_flags": cpu_flags,
        "min_hw": min_hw if has_dropped_w else None,
        "has_dropped_w": has_dropped_w,
        "keep_refs": keep_refs,
    }
