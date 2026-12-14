"""Веса сети «человек есть / нет» для дома: `.tflite` → `core/person_model.npz` (`core/person.py`).

Текущая модель — MobileNetV2 α=0,25, обученная на датасете Wake Vision (6 млн изображений,
Harvard Edge, Apache-2.0):
https://github.com/harvard-edge/Wake_Vision/raw/main/model_zoo/wv_quality_mobilenetv2.tflite

⚠ Скрипт разработчика, в доме не работает: разбор `.tflite` требует пакета `tflite` (pip), а у дома его
нет и не будет (образ HA на musl, объекты бывают офлайн). Дом читает готовый `.npz` голым numpy.
Поддерживаются float32 и квантованные INT8/UINT8 модели (с деквантованием весов в float16),
остаточные связи (`ADD`) и явный `PAD`.

    pip install tflite numpy
    python3 scripts/person_model.py wv_quality_mobilenetv2.tflite custom_components/mega_home/core/person_model.npz --size 160
"""

from __future__ import annotations

import argparse

import numpy as np
import tflite
from tflite.ActivationFunctionType import ActivationFunctionType
from tflite.BuiltinOperator import BuiltinOperator
from tflite.Padding import Padding

KINDS = {
    "CONV_2D": "conv",
    "DEPTHWISE_CONV_2D": "dw",
    "ADD": "add",
    "AVERAGE_POOL_2D": "pool",
    "MEAN": "pool",
    "FULLY_CONNECTED": "fc",
    "SOFTMAX": "softmax",
}
SKIP = {"RESHAPE", "QUANTIZE", "DEQUANTIZE", "SHAPE", "STRIDED_SLICE", "PACK"}
DTYPES = {0: np.float32, 2: np.int32, 3: np.uint8, 9: np.int8}


def _dequant(model, graph, index: int) -> np.ndarray | None:
    if index < 0:
        return None
    tensor = graph.Tensors(index)
    raw = model.Buffers(tensor.Buffer()).DataAsNumpy()
    if isinstance(raw, int) or not len(raw):
        return None
    ttype = tensor.Type()
    if ttype not in DTYPES:
        raise SystemExit(f"неподдерживаемый тип тензора {ttype}")
    shape = tuple(tensor.ShapeAsNumpy())
    arr = np.frombuffer(raw.tobytes(), DTYPES[ttype]).reshape(shape).astype(np.float32)
    if ttype == 0:
        return arr
    quant = tensor.Quantization()
    scales = quant.ScaleAsNumpy() if quant and not isinstance(quant.ScaleAsNumpy(), int) else None
    zps = quant.ZeroPointAsNumpy() if quant and not isinstance(quant.ZeroPointAsNumpy(), int) else None
    if scales is not None and len(scales):
        s = scales.astype(np.float32)
        z = zps.astype(np.float32) if zps is not None and len(zps) else np.zeros_like(s)
        if len(s) > 1:
            bcast = [1] * len(shape)
            bcast[quant.QuantizedDimension()] = len(s)
            arr = (arr - z.reshape(bcast)) * s.reshape(bcast)
        else:
            arr = (arr - z[0]) * s[0]
    return arr


def _input_scale(graph) -> float:
    tensor = graph.Tensors(int(graph.InputsAsNumpy()[0]))
    if tensor.Type() == 3:
        quant = tensor.Quantization()
        scales = quant.ScaleAsNumpy() if quant and not isinstance(quant.ScaleAsNumpy(), int) else None
        if scales is not None and len(scales) and float(scales[0]) == 1.0:
            return 1.0
    return 1.0 / 255.0


def main(source: str, target: str, size: int | None) -> None:
    model = tflite.Model.GetRootAsModel(open(source, "rb").read(), 0)
    graph = model.Subgraphs(0)
    names = {v: k for k, v in BuiltinOperator.__dict__.items() if not k.startswith("_")}

    produced_at = {int(graph.InputsAsNumpy()[0]): -1}
    for i in range(graph.OperatorsLength()):
        for out_idx in graph.Operators(i).OutputsAsNumpy():
            produced_at[int(out_idx)] = i

    skip_tensors: set[int] = set()
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        if names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())] == "ADD":
            a, b = (int(x) for x in op.InputsAsNumpy())
            skip_tensors.add(a if produced_at[a] < produced_at[b] else b)

    kinds, strides, same, acts, saves, pads, arrays = [], [], [], [], [], [], {}
    pending_pad = (0, 0, 0, 0)
    cur_t = int(graph.InputsAsNumpy()[0])
    skip_t: int | None = None
    has_softmax = False

    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        name = names[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        inputs = [int(x) for x in op.InputsAsNumpy()]
        outputs = [int(x) for x in op.OutputsAsNumpy()]
        if name in SKIP:
            if inputs and inputs[0] == cur_t:
                cur_t = outputs[0]
                if outputs[0] in skip_tensors:
                    skip_t = outputs[0]
            continue
        if name == "PAD":
            buf = model.Buffers(graph.Tensors(inputs[1]).Buffer()).DataAsNumpy()
            raw_p = np.frombuffer(buf.tobytes(), np.int32).reshape(-1, 2)
            pending_pad = (int(raw_p[1, 0]), int(raw_p[1, 1]), int(raw_p[2, 0]), int(raw_p[2, 1]))
            cur_t = outputs[0]
            continue
        if name not in KINDS:
            raise SystemExit(f"операция {name} исполнителю дома неизвестна")
        if name == "ADD":
            if {inputs[0], inputs[1]} != {skip_t, cur_t}:
                raise SystemExit(f"непоследовательная ветка ADD в слое {i}: {inputs} vs ({skip_t}, {cur_t})")
            skip_t = outputs[0] if outputs[0] in skip_tensors else None
        elif inputs[0] != cur_t:
            raise SystemExit(f"разветвление графа в слое {i} ({name}): вход {inputs[0]}, ожидался {cur_t}")

        stride, is_same, act = 1, False, 0
        if name in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            options = (tflite.Conv2DOptions if name == "CONV_2D" else tflite.DepthwiseConv2DOptions)()
            options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
            stride, is_same = options.StrideH(), options.Padding() == Padding.SAME
            act = {ActivationFunctionType.RELU: 1, ActivationFunctionType.RELU6: 2}.get(
                options.FusedActivationFunction(), 0
            )

        n = len(kinds)
        if name in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            w = _dequant(model, graph, inputs[1])
            if w is None:
                raise SystemExit(f"нет весов у слоя {i} ({name})")
            arrays[f"w{n}"] = w.astype(np.float16)
            bias = _dequant(model, graph, inputs[2]) if len(inputs) > 2 else None
            if bias is not None:
                arrays[f"b{n}"] = bias.astype(np.float16)
        if name == "SOFTMAX":
            has_softmax = True
        save = outputs[0] in skip_tensors
        if save and name != "ADD":
            skip_t = outputs[0]
        kinds.append(KINDS[name])
        strides.append(stride)
        same.append(is_same)
        acts.append(act)
        saves.append(save)
        pads.append(pending_pad)
        pending_pad = (0, 0, 0, 0)
        cur_t = outputs[0]

    if not has_softmax:
        kinds.append("softmax")
        strides.append(1)
        same.append(False)
        acts.append(0)
        saves.append(False)
        pads.append((0, 0, 0, 0))

    in_size = size or int(graph.Tensors(int(graph.InputsAsNumpy()[0])).ShapeAsNumpy()[1])
    np.savez_compressed(
        target,
        kinds=np.array(kinds),
        strides=np.array(strides, np.int8),
        same=np.array(same),
        acts=np.array(acts, np.int8),
        saves=np.array(saves),
        pads=np.array(pads, np.int8),
        size=np.array(in_size),
        person=np.array(1),
        scale=np.array(_input_scale(graph), np.float32),
        **arrays,
    )
    print(f"{target}: {len(kinds)} слоёв, вход {in_size}×{in_size}, scale={_input_scale(graph)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--size", type=int, default=None)
    args = parser.parse_args()
    main(args.source, args.target, args.size)
