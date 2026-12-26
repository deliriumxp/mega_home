"""Тесты распознавания автомобильных номеров РФ (ГОСТ Р 50577 тип 1)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mega_home.core import nn, plate, plate_watch, recorder_events, video_reader, video_spec


def test_normalize_plate_lat_and_cyr():
    assert plate.normalize_plate("a123bc 77") == "А123ВС77"
    assert plate.normalize_plate("А 123 вс-777") == "А123ВС777"
    assert plate.normalize_plate("e001kx197") == "Е001КХ197"


def test_prepare_known_indexes_by_canonical_plate():
    known = plate.prepare_known([
        {"id": "p_1", "plate": "a123bc77", "label": "Иван"},
        {"id": "", "plate": "B222BB77", "label": "Пустой id"},
    ])
    assert list(known.keys()) == ["А123ВС77"]
    assert known["А123ВС77"] == {"id": "p_1", "plate": "А123ВС77", "label": "Иван"}


def test_tune_of_clamps_bounds():
    t = plate.tune_of({"threshold": 0.01, "ocrThreshold": 2.0, "confirmHits": 99, "minPlateW": 4, "detWidth": 64, "detHeight": 9999})
    assert t.threshold == 0.15
    assert t.ocr_threshold == 0.98
    assert t.confirm_hits == 5
    assert t.min_plate_w == 16
    assert t.det_width == 256
    assert t.det_height == 768


def test_plate_det_model_loads_native_and_runs():
    from mega_home.core import native_nn

    assert plate.DET_MODEL.is_file()
    graph = nn.load_graph(np, plate.DET_MODEL)
    assert graph.get("strides") == (8, 16, 32)
    assert "_native" in graph
    x = np.zeros((3, 384, 640), dtype=np.float32)
    outs = nn.run_graph(np, graph, x)
    assert [o.shape for o in outs] == [(5, 48, 80), (5, 24, 40), (5, 12, 20)]
    np_graph = {k: v for k, v in graph.items() if k != "_native"}
    outs_np = nn.run_graph(np, np_graph, x)
    outs_fp = native_nn.run_graph(np, graph["_native"], x, cpu_flags=0)
    for a, b, f in zip(outs, outs_np, outs_fp):
        assert float(np.abs(f - b).max()) < 1e-3
        # INT8 ускоренный путь сохраняет близость выходов и вероятностей объекта к FP32.
        pa, pb = 1.0 / (1.0 + np.exp(-np.clip(a[4], -40, 40))), 1.0 / (1.0 + np.exp(-np.clip(b[4], -40, 40)))
        assert float(np.abs(pa - pb).max()) < 0.02


def test_plate_ocr_model_loads_native_and_runs():
    from mega_home.core import native_nn

    assert plate.OCR_MODEL.is_file()
    graph = nn.load_graph(np, plate.OCR_MODEL)
    assert "_native" in graph
    assert "cct" in graph
    cct = graph["cct"]
    h, w = int(cct["h"]), int(cct["w"])
    x = np.random.default_rng(7).uniform(0.0, 1.0, size=(3, h, w)).astype(np.float32)
    out = nn.run_graph(np, graph, x)[0]
    assert out.shape[0] == 64 and out.shape[1] * out.shape[2] == int(cct["pos"].shape[0])
    np_graph = {k: v for k, v in graph.items() if k != "_native"}
    out_np = nn.run_graph(np, np_graph, x)[0]
    out_fp = native_nn.run_graph(np, graph["_native"], x, cpu_flags=0)[0]
    assert float(np.abs(out_fp - out_np).max()) < 1e-3
    cos = float(np.dot(out.reshape(-1), out_np.reshape(-1)) / (np.linalg.norm(out) * np.linalg.norm(out_np) + 1e-12))
    assert cos > 0.999
    probs = plate._run_cct(np, cct, out)
    assert probs.shape == (9, 37)


def test_plate_watch_fast_clear_and_near_match():
    emitted: list[tuple[str, dict, object]] = []
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"plate": {"confirmHits": 2, "fastThreshold": 0.85, "fastMinChar": 0.65}})),
        record=None,
        rec=SimpleNamespace(plates={}),
        emit=lambda ev, data, file: emitted.append((ev, data, file)),
        note_live_change=lambda: None,
    )
    watch = plate_watch.PlateWatch(pipe)  # type: ignore[arg-type]

    # Один предельно чёткий кадр подтверждается сразу.
    watch._observe({"plates": [{"number": "М295РЕ43", "id": "", "label": "", "score": 0.94, "minChar": 0.82, "detScore": 0.80, "box": [0.4, 0.5, 0.1, 0.04], "shot": b"s"}]}, at=10.0, now=1.0)
    assert len(emitted) == 1
    assert emitted[0][1]["number"] == "М295РЕ43"

    # Два соседних кадра с расхождением в 1 символ склеиваются в более уверенный.
    watch._observe({"plates": [{"number": "К048ОО42", "id": "", "label": "", "score": 0.72, "minChar": 0.45, "detScore": 0.70, "box": [0.7, 0.6, 0.05, 0.04], "shot": b"s1"}]}, at=11.0, now=2.0)
    assert len(emitted) == 1
    watch._observe({"plates": [{"number": "К048ОО43", "id": "", "label": "", "score": 0.83, "minChar": 0.60, "detScore": 0.76, "box": [0.7, 0.6, 0.05, 0.04], "shot": b"s2"}]}, at=12.0, now=2.5)
    assert len(emitted) == 2
    assert emitted[1][1]["number"] == "К048ОО43"


def test_plate_watch_confirm_and_leave():
    emitted: list[tuple[str, dict, object]] = []
    marked: list[tuple] = []
    unmarked: list[float] = []

    class FakeEvents:
        def mark_plate(self, number, at, label=None, picture=None, score=None):
            marked.append((number, label, score))

        def unmark_plate(self, at):
            unmarked.append(at)

    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"plate": {"confirmHits": 2, "ocrThreshold": 0.55}})),
        record=SimpleNamespace(events=FakeEvents()),
        emit=lambda ev, data, file: emitted.append((ev, data, file)),
        note_live_change=lambda: None,
    )
    watch = plate_watch.PlateWatch(pipe)  # type: ignore[arg-type]

    # Неизвестный номер подтверждается только со второго попадания.
    res_unknown = {"plates": [{"number": "А123ВС77", "id": "", "label": "", "score": 0.82, "box": [0.2, 0.5, 0.15, 0.05], "shot": b"jpg"}]}
    watch._observe(res_unknown, at=100.0, now=10.0)
    assert emitted == []
    watch._observe(res_unknown, at=101.0, now=11.0)
    assert len(emitted) == 1
    assert emitted[0][0] == "plate"
    assert emitted[0][1]["plate"] == "start"
    assert emitted[0][1]["number"] == "А123ВС77"
    assert emitted[0][1]["text"] == "А123ВС77"
    assert marked == [("А123ВС77", None, 0.82)]

    # Известный номер с высокой уверенностью подтверждается сразу.
    res_known = {"plates": [{"number": "Е777КХ777", "id": "p_1", "label": "Олег", "score": 0.88, "box": [0.4, 0.5, 0.15, 0.05], "shot": b"jpg2"}]}
    watch._observe(res_known, at=102.0, now=12.0)
    assert len(emitted) == 2
    assert emitted[1][1]["plateId"] == "p_1"
    assert emitted[1][1]["label"] == "Олег"
    assert emitted[1][1]["text"] == "А123ВС77, Е777КХ777"

    # Уход всех номеров.
    watch.close()
    stops = [d for ev, d, _ in emitted if ev == "plate" and d.get("plate") == "stop"]
    assert len(stops) == 2
    assert stops[-1].get("empty") is True
    assert len(unmarked) == 1


def test_recorder_events_plate_mark_and_filter(tmp_path: Path):
    marks = recorder_events.EventMarks(tmp_path)
    marks.open(1000.0, b"motion")
    marks.mark_plate("А123ВС77", 1002.0, label="Иван", picture=b"plate_jpg", score=0.91)
    marks.unmark_plate(1005.0)
    marks.close(1010.0)
    marks.recorded(995.0, 1015.0, 5.0, 5.0)
    recorder_events.write(marks.take())

    rows = recorder_events.read(tmp_path, 990.0, 1020.0, labels={"plate"})
    assert len(rows) == 1
    assert rows[0]["plate"] == "А123ВС77"
    assert rows[0]["plateLabel"] == "Иван"
    assert rows[0]["scores"]["plate"] == 0.91
    assert "plate" in rows[0]["labels"]

    hit = recorder_events.read(tmp_path, 990.0, 1020.0, plates={"А123ВС77"})
    miss = recorder_events.read(tmp_path, 990.0, 1020.0, plates={"Х999ХХ99"})
    assert len(hit) == 1
    assert miss == []


def test_recorder_events_plate_opens_and_closes_own_mark_without_motion(tmp_path: Path):
    marks = recorder_events.EventMarks(tmp_path)
    # Номер распознан без открытого окна движения (например, при живом просмотре или пропуске движения камерой).
    marks.mark_plate("М456НО777", 2000.0, label="Марина", picture=b"p1", score=0.75)
    marks.mark_plate("М456НО777", 2002.0, label="Марина", picture=b"p2", score=0.92)
    active = marks.active_rows(1990.0, 2010.0, labels={"plate"})
    assert len(active) == 1
    assert active[0]["plate"] == "М456НО777"
    assert active[0]["scores"]["plate"] == 0.92
    assert active[0]["stop"] is None

    marks.unmark_plate(2005.0)
    assert marks._open() is None
    marks.recorded(1995.0, 2015.0, 5.0, 5.0)
    recorder_events.write(marks.take())

    rows = recorder_events.read(tmp_path, 1990.0, 2010.0, labels={"plate"})
    assert len(rows) == 1
    assert rows[0]["plate"] == "М456НО777"
    assert rows[0]["plateLabel"] == "Марина"
    assert rows[0]["stop"] == 2005000

    # Если движение открылось поверх метки номера, уход номера не должен закрывать окно движения.
    marks.mark_plate("А001АА77", 2020.0, score=0.8)
    marks.open(2021.0, b"motion")
    marks.unmark_plate(2023.0)
    assert marks._open() is not None
    marks.close(2025.0)
    assert marks._open() is None


def test_video_reader_enables_fast_latest_for_plate():
    sec = video_spec.video_section({
        "video": {
            "storage": "/mnt/rec",
            "plates": [{"id": "p_1", "plate": "А123ВС77", "label": "Иван"}],
            "cameras": [{
                "id": "cam1",
                "streams": {"main": {"name": "cam1", "source": "rtsp://127.0.0.1/main"}},
                "detect": {"stream": "main", "fps": 5, "plate": {"threshold": 0.45, "frameWidth": 960}},
            }],
        },
    })
    assert sec is not None
    assert sec.plates == ({"id": "p_1", "plate": "А123ВС77", "label": "Иван"},)
    specs = video_reader.reader_plan(sec.cameras[0], Path("/tmp/c"), False)
    assert len(specs) == 1
    assert specs[0].latest_fps == 2.0
    assert specs[0].latest_width == 960


def test_plate_recognize_jpeg_draft_decode_and_lazy_shot(monkeypatch):
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), (40, 50, 60)).save(buf, "JPEG")
    raw = buf.getvalue()
    det_sizes: list[tuple[int, int]] = []
    ocr_sizes: list[tuple[int, int]] = []
    ocr_boxes: list[tuple[float, float, float, float]] = []

    monkeypatch.setattr(plate, "load_graph", lambda *_a, **_kw: {})

    # 1. Пустой кадр 1080p — libjpeg draft 1/2 (960x540), полный 1080p не догружается.
    def fake_det_empty(_np, _m, img, **_kw):
        det_sizes.append(img.size)
        return []

    monkeypatch.setattr(plate, "detect_plates", fake_det_empty)
    r_empty = plate.recognize_jpeg(np, raw, {})
    assert r_empty["plates"] == []
    assert det_sizes == [(960, 540)]

    # 2. Табличка найдена — координаты пересчитываются в 1920x1080, OCR получает полный 1920x1080.
    def fake_det_hit(_np, _m, img, **_kw):
        det_sizes.append(img.size)
        return [(0.88, (400.0, 250.0, 460.0, 270.0))]

    def fake_ocr(_np, _m, img, box):
        ocr_sizes.append(img.size)
        ocr_boxes.append(box)
        return "А123ВС77", 0.85, 0.72

    monkeypatch.setattr(plate, "detect_plates", fake_det_hit)
    monkeypatch.setattr(plate, "read_plate", fake_ocr)
    r_hit = plate.recognize_jpeg(np, raw, {})
    assert len(r_hit["plates"]) == 1
    assert ocr_sizes == [(1920, 1080)]
    assert ocr_boxes == [(800.0, 500.0, 920.0, 540.0)]
    assert r_hit["plates"][0]["shot"]

    # 3. Уже активный номер с нелучшей уверенностью — снимок события не сжимается.
    r_skip = plate.recognize_jpeg(np, raw, {}, active_scores={"А123ВС77": 0.90})
    assert r_skip["plates"][0]["shot"] is None
    r_better = plate.recognize_jpeg(np, raw, {}, active_scores={"А123ВС77": 0.70})
    assert r_better["plates"][0]["shot"]


def test_plate_relative_size_and_motion_filter(monkeypatch):
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), (40, 50, 60)).save(buf, "JPEG")
    raw = buf.getvalue()
    ocr_calls: list[tuple[float, float, float, float]] = []
    monkeypatch.setattr(plate, "load_graph", lambda *_a, **_kw: {})
    monkeypatch.setattr(plate, "read_plate", lambda _np, _m, _img, box: (ocr_calls.append(box), ("А123ВС77", 0.88, 0.75))[1])

    # 1. Мелкая табличка (42x20 на 1080p → 2.2% ширины < minBoxFrac 2.4%) полностью игнорируется до декода 1080p и OCR.
    monkeypatch.setattr(plate, "detect_plates", lambda *_a, **_kw: [(0.75, (300.0, 250.0, 321.0, 260.0))])
    r_tiny = plate.recognize_jpeg(np, raw, {})
    assert r_tiny["plates"] == [] and r_tiny["boxOnly"] == [] and r_tiny["parkedBoxes"] == []
    assert ocr_calls == []

    # 2. Средняя табличка (52x16 на 1080p → между minBoxFrac 2.4% и minPlateFrac 3.2%) не вызывает OCR, уходит в parkedBoxes.
    monkeypatch.setattr(plate, "detect_plates", lambda *_a, **_kw: [(0.75, (300.0, 250.0, 326.0, 258.0))])
    r_mid = plate.recognize_jpeg(np, raw, {})
    assert r_mid["plates"] == [] and r_mid["boxOnly"] == [] and len(r_mid["parkedBoxes"]) == 1
    assert ocr_calls == []

    # 3. Крупная табличка (120x40 на 1080p = 6.25% ширины) вне зоны движения не запускает OCR.
    no_roi = plate.tune_of({"roiMaxFrac": 0.0})
    monkeypatch.setattr(plate, "detect_plates", lambda *_a, **_kw: [(0.85, (400.0, 250.0, 460.0, 270.0))])
    r_static = plate.recognize_jpeg(np, raw, {}, tune=no_roi, motion_boxes=[[0.0, 0.0, 0.1, 0.1]])
    assert r_static["plates"] == [] and len(r_static["parkedBoxes"]) == 1
    assert ocr_calls == []

    # 4. Та же табличка в зоне движения — проходит в OCR; при skip_ocr_boxes — пропускается.
    r_moving = plate.recognize_jpeg(np, raw, {}, tune=no_roi, motion_boxes=[[0.38, 0.42, 0.18, 0.2]])
    assert len(r_moving["plates"]) == 1 and len(ocr_calls) == 1
    nbox = r_moving["plates"][0]["box"]
    r_cooldown = plate.recognize_jpeg(np, raw, {}, tune=no_roi, motion_boxes=[[0.38, 0.42, 0.18, 0.2]], skip_ocr_boxes=[nbox])
    assert r_cooldown["plates"] == [] and len(r_cooldown["parkedBoxes"]) == 1 and len(ocr_calls) == 1


def test_plate_watch_suppresses_stationary_failed_box_and_keeps_live_view():
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"plate": {"parkedHits": 2, "parkedRecheckSec": 10.0}})),
        record=None,
        rec=SimpleNamespace(plates={}),
        emit=lambda *_a: None,
        note_live_change=lambda: None,
    )
    watch = plate_watch.PlateWatch(pipe)  # type: ignore[arg-type]
    box = [0.6, 0.5, 0.05, 0.025]
    # Первая неудачная попытка OCR — ещё считается движущейся; вторая на том же месте — уходит в _parked.
    assert watch._observe({"plates": [], "boxOnly": [box], "parkedBoxes": []}, at=1.0, now=1.0) is True
    assert watch._observe({"plates": [], "boxOnly": [box], "parkedBoxes": []}, at=2.0, now=2.0) is False
    assert len(watch._parked) == 1
    # В фоне parkedBoxes не держат цикл активным и не рисуют живые рамки; при просмотре живьём — рамка видна.
    assert watch._observe({"plates": [], "boxOnly": [], "parkedBoxes": [box]}, at=3.0, now=3.0, watching=False) is False
    assert watch._observe({"plates": [], "boxOnly": [], "parkedBoxes": [box]}, at=4.0, now=4.0, watching=True) is False
    assert len(watch.live_boxes()) == 1


def test_detect_plates_decodes_ltrb5_head(monkeypatch):
    from PIL import Image

    def fake_run(_np, _m, _arr):
        head = np.full((5, 24, 40), -10.0, dtype=np.float32)
        # Ячейка (x=20, y=12), шаг 16 → центр (328, 200); softplus(1.5) ≈ 1.7014 шага (~27 px).
        head[0:4, 12, 20] = np.array([2.0, 0.5, 2.0, 0.5], dtype=np.float32)
        head[4, 12, 20] = 3.0
        return [np.full((5, 48, 80), -10.0, dtype=np.float32), head, np.full((5, 12, 20), -10.0, dtype=np.float32)]

    monkeypatch.setattr(plate, "run_graph", fake_run)
    img = Image.new("RGB", (640, 360), (50, 50, 50))
    found = plate.detect_plates(np, {"strides": (8, 16, 32)}, img, score_thr=0.4)
    assert len(found) == 1
    sc, (x0, y0, x1, y1) = found[0]
    assert sc > 0.9
    assert 285.0 < x0 < 305.0 and 350.0 < x1 < 370.0
    assert 165.0 < y0 < 180.0 and 195.0 < y1 < 210.0


def test_plate_битый_jpeg_припаркованные_не_вытесняют_движущийся_и_истёкшее_движение(monkeypatch):
    import io
    from PIL import Image

    # 1. Битый JPEG возвращает пустой ответ без исключения.
    bad = plate.recognize_jpeg(np, b"corrupt-jpeg", {})
    assert bad["plates"] == [] and bad["boxOnly"] == [] and bad["parkedBoxes"] == []

    # 2. 4 припаркованные машины вне движения не вытесняют 5-ю движущуюся табличку за предел maxPlates=4.
    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), (40, 50, 60)).save(buf, "JPEG")
    raw = buf.getvalue()
    monkeypatch.setattr(plate, "load_graph", lambda *_a, **_kw: {})
    parked_boxes = [(0.95 - i * 0.01, (50.0 + i * 70.0, 50.0, 110.0 + i * 70.0, 70.0)) for i in range(4)]
    moving_box = (0.70, (400.0, 350.0, 460.0, 370.0))
    monkeypatch.setattr(plate, "detect_plates", lambda *_a, **_kw: [*parked_boxes, moving_box])
    monkeypatch.setattr(plate, "read_plate", lambda *_a, **_kw: ("А123ВС77", 0.90, 0.80))
    res = plate.recognize_jpeg(np, raw, {}, tune=plate.tune_of({"maxPlates": 4, "roiMaxFrac": 0.0}), motion_boxes=[[0.38, 0.60, 0.18, 0.20]])
    assert len(res["plates"]) == 1 and res["plates"][0]["number"] == "А123ВС77"
    assert len(res["parkedBoxes"]) == 4

    # 3. Истёкшее окно _motion_boxes возвращает None (как пустое), не ломая следующий кадр.
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"plate": {"motionWinSec": 2.0}})),
        record=None, rec=SimpleNamespace(plates={}), emit=lambda *_a: None, note_live_change=lambda: None,
    )
    watch = plate_watch.PlateWatch(pipe)  # type: ignore[arg-type]
    watch._motion_boxes = [(1.0, [[0.1, 0.1, 0.2, 0.2]])]  # noqa: SLF001
    assert watch._recent_motion(10.0, watch.tune) is None  # noqa: SLF001


def test_plate_roi_вырезает_область_движения_и_пересчитывает_координаты(monkeypatch):
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1920, 1080), (40, 50, 60)).save(buf, "JPEG")
    raw = buf.getvalue()
    seen: list[tuple[tuple[int, int], int, int]] = []
    ocr_boxes: list[tuple[float, float, float, float]] = []

    monkeypatch.setattr(plate, "load_graph", lambda *_a, **_kw: {})

    def fake_det(_np, _m, img, **kw):
        seen.append((img.size, int(kw["det_w"]), int(kw["det_h"])))
        cx, cy = img.width * 0.5, img.height * 0.5
        return [(0.9, (cx - 30.0, cy - 10.0, cx + 30.0, cy + 10.0))]

    monkeypatch.setattr(plate, "detect_plates", fake_det)
    monkeypatch.setattr(plate, "read_plate", lambda _np, _m, _img, box: (ocr_boxes.append(box), ("В777ОР77", 0.9, 0.8))[1])

    res = plate.recognize_jpeg(np, raw, {}, motion_boxes=[[0.40, 0.45, 0.15, 0.15]])
    assert len(seen) == 1
    roi_size, det_w, det_h = seen[0]
    assert roi_size[0] < 600 and det_w < 640 and det_h < 384
    assert len(res["plates"]) == 1 and res["plates"][0]["number"] == "В777ОР77"
    bx, by, bw, bh = res["plates"][0]["box"]
    assert 0.35 < bx < 0.55 and 0.40 < by < 0.60 and bw > 0.05 and bh > 0.02
    assert len(ocr_boxes) == 1 and ocr_boxes[0][0] > 700.0


def test_plate_watch_наследует_маску_камеры_и_использует_настраиваемый_max_hold_s() -> None:
    from types import SimpleNamespace
    from mega_home.core import plate_watch

    mask = [[[0.0, 0.0], [1.0, 0.0], [1.0, 0.4], [0.0, 0.4]]]
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam-pl", detect=SimpleNamespace(params={"mask": mask, "plate": {"maxHoldSec": 240}})),
        rec=SimpleNamespace(),
    )
    pw = plate_watch.PlateWatch(pipe)  # type: ignore[arg-type]
    assert pw.mask == mask
    assert pw.tune.max_hold_s == 240.0
    assert plate.tune_of({}).max_hold_s == 180.0
    # Явный `plate.mask = []` перекрывает общую маску камеры.
    pipe_empty = SimpleNamespace(
        plan=SimpleNamespace(id="cam-pl2", detect=SimpleNamespace(params={"mask": mask, "plate": {"mask": []}})),
        rec=SimpleNamespace(),
    )
    assert plate_watch.PlateWatch(pipe_empty).mask == []  # type: ignore[arg-type]


def test_plate_ocr_выбирает_валидный_код_региона_рф_и_отсекает_невозможные() -> None:
    from mega_home.core import plate_ocr

    assert plate_ocr.is_valid_region("77")
    assert plate_ocr.is_valid_region("777")
    assert plate_ocr.is_valid_region("977")
    assert plate_ocr.is_valid_region("180")
    assert not plate_ocr.is_valid_region("00")
    assert not plate_ocr.is_valid_region("077")
    assert not plate_ocr.is_valid_region("412")

    alpha = "0123456789ABEKMHOPCTYX_"
    probs = np.full((9, len(alpha)), 1e-4, dtype=np.float32)
    # А123ВС + невозможный регион 077 (0 чуть выше 7, но 777 валиден, а 077 нет!)
    for si, ch in enumerate("A123BC"):
        probs[si, alpha.index(ch)] = 0.95
    probs[6, alpha.index("0")] = 0.55
    probs[6, alpha.index("7")] = 0.40
    probs[7, alpha.index("7")] = 0.92
    probs[8, alpha.index("7")] = 0.90
    probs /= probs.sum(axis=-1, keepdims=True)

    num_checked, _, _ = plate_ocr.decode_probs(np, probs, alpha, check_region=True)
    num_raw, _, _ = plate_ocr.decode_probs(np, probs, alpha, check_region=False)
    assert num_raw == "А123ВС077"
    assert num_checked == "А123ВС777"


def test_plate_watch_посимвольное_голосование_собирает_номер_из_смазанных_кадров() -> None:
    emitted: list[tuple[str, dict, object]] = []
    pipe = SimpleNamespace(
        plan=SimpleNamespace(id="cam1", detect=SimpleNamespace(params={"plate": {"confirmHits": 2, "ocrThreshold": 0.55, "minCharScore": 0.35}})),
        record=None,
        rec=SimpleNamespace(plates={"А173ВС77": {"id": "p_7", "plate": "А173ВС77", "label": "Гость"}}),
        emit=lambda ev, data, file: emitted.append((ev, data, file)),
        note_live_change=lambda: None,
    )
    watch = plate_watch.PlateWatch(pipe)  # type: ignore[arg-type]

    # Кадр 1: смазана 3-я цифра (2=0.45, 7=0.38 -> ошибочно "2"), зато чёткая 5-я буква "С" (0.96).
    slots1 = [
        [("А", 0.96)], [("1", 0.95)], [("2", 0.45), ("7", 0.38)], [("3", 0.94)],
        [("В", 0.95)], [("С", 0.96), ("О", 0.02)], [("7", 0.95)], [("7", 0.95)], [("_", 0.97)],
    ]
    # Кадр 2: чёткая 3-я цифра "7" (0.95), но смазана 5-я буква (О=0.48, С=0.40 -> ошибочно "О"), кадр крупнее (quality=1.5).
    slots2 = [
        [("А", 0.97)], [("1", 0.96)], [("7", 0.95), ("2", 0.02)], [("3", 0.96)],
        [("В", 0.95)], [("О", 0.48), ("С", 0.40)], [("7", 0.96)], [("7", 0.96)], [("_", 0.97)],
    ]
    box = [0.3, 0.5, 0.12, 0.05]
    # Оба кадра прошли как weakPlates (поодиночке ошибочны в разных позициях), но голосованием собирают верный А173ВС77!
    watch._observe({"plates": [], "boxOnly": [box], "weakPlates": [{"number": "А123ВС77", "score": 0.88, "minChar": 0.30, "detScore": 0.7, "box": box, "slotProbs": slots1, "quality": 1.0, "shot": b"s1"}]}, at=10.0, now=1.0)
    assert emitted == []
    watch._observe({"plates": [], "boxOnly": [box], "weakPlates": [{"number": "А173ВО77", "score": 0.89, "minChar": 0.32, "detScore": 0.75, "box": box, "slotProbs": slots2, "quality": 1.5, "shot": b"s2"}]}, at=11.0, now=1.5)
    assert len(emitted) == 1
    assert emitted[0][1]["number"] == "А173ВС77"
    assert emitted[0][1]["plateId"] == "p_7"


def test_plate_ocr_автоконтраст_трогает_только_тёмные_кропы() -> None:
    from mega_home.core import plate_ocr

    bright = np.linspace(10, 245, 40 * 100 * 3, dtype=np.float32).reshape(40, 100, 3).astype(np.uint8)
    assert plate_ocr.auto_contrast_rgb(np, bright) is None

    dark = np.linspace(15, 70, 40 * 100 * 3, dtype=np.float32).reshape(40, 100, 3).astype(np.uint8)
    enh = plate_ocr.auto_contrast_rgb(np, dark)
    assert enh is not None
    assert int(enh.max()) > 220 and int(enh.min()) < 20

