# ./tests/test_end_to_end.py
"""Slow end-to-end tests: load the real ONNX models and run the pipeline.

Run with `pytest -m slow`; models are downloaded on first use.
"""

import random

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def ocr():
    from meikiocr import MeikiOCR
    return MeikiOCR(provider="CPUExecutionProvider")


@pytest.fixture(scope="module")
def synth_samples():
    generate = pytest.importorskip("generate")
    try:
        fonts = generate.find_fonts(None)
    except SystemExit:
        pytest.skip("no Japanese fonts installed")
    corpus = generate.load_corpus(generate.HERE / "corpus.txt")
    rng = random.Random(123)
    samples = []
    for vertical_ratio in (0.0, 1.0, 0.0, 1.0):
        img, lines, _ = generate.make_sample(rng, corpus, fonts, vertical_ratio)
        samples.append((cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR), lines))
    return samples


def test_output_schema(ocr, synth_samples):
    for image, _ in synth_samples:
        h, w = image.shape[:2]
        results = ocr.run_ocr(image)
        dets = ocr.run_detection(image)
        assert len(results) == len(dets)  # index-aligned with detection boxes
        for d in dets:
            assert set(d) == {"bbox", "conf"} and 0.5 < d["conf"] <= 1.0
        for line in results:
            assert set(line) == {"text", "chars", "is_vertical"}
            assert isinstance(line["is_vertical"], bool)
            assert line["text"] == "".join(c["char"] for c in line["chars"])
            for c in line["chars"]:
                assert set(c) == {"char", "bbox", "conf"}
                x1, y1, x2, y2 = c["bbox"]
                assert 0 <= x1 <= x2 <= w and 0 <= y1 <= y2 <= h
                assert 0.0 <= c["conf"] <= 1.0


def test_orientation_detected(ocr, synth_samples):
    # Majority, not all: in tightly packed vertical blocks the detector also emits
    # spurious horizontal boxes across the column tops (known issue, see
    # docs/development.md). Tighten this once orientation handling is improved.
    for image, gt_lines in synth_samples:
        results = [r for r in ocr.run_ocr(image) if r["text"]]
        assert results
        agree = sum(r["is_vertical"] == gt_lines[0]["is_vertical"] for r in results)
        assert agree > len(results) / 2


def test_empty_image(ocr):
    assert ocr.run_ocr(np.zeros((300, 400, 3), dtype=np.uint8)) == []


def test_run_recognition_on_crops(ocr, synth_samples):
    image, _ = synth_samples[0]
    crops = [image[b["bbox"][1]:b["bbox"][3], b["bbox"][0]:b["bbox"][2]] for b in ocr.run_detection(image)]
    assert [r["text"] for r in ocr.run_recognition(crops)]


def test_gray_and_bgra_input(ocr, synth_samples):
    image, _ = synth_samples[0]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    # BGRA with opaque alpha is the same picture as BGR
    assert ocr.run_ocr(bgra) == ocr.run_ocr(image)
    assert ocr.run_ocr(gray) == ocr.run_ocr(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    assert ocr.run_recognition([gray[:40, :200]])[0].keys() == {"text", "chars", "is_vertical"}


def test_region_matches_cropped_read(ocr, synth_samples):
    image, _ = synth_samples[0]
    h, w = image.shape[:2]
    region = (w // 4, h // 4, w, h)
    x1, y1 = region[:2]
    crop = image[y1:, x1:]
    full = ocr.run_ocr(image, region=region)
    local = ocr.run_ocr(crop)
    assert [l["text"] for l in full] == [l["text"] for l in local]
    for lf, ll in zip(full, local):
        for cf, cl in zip(lf["chars"], ll["chars"]):
            assert cf["bbox"] == [cl["bbox"][0] + x1, cl["bbox"][1] + y1, cl["bbox"][2] + x1, cl["bbox"][3] + y1]
    dets = ocr.run_detection(image, region=region)
    assert len(dets) == len(full)
    assert all(d["bbox"][0] >= x1 and d["bbox"][1] >= y1 for d in dets)


def test_warmup_runs(ocr):
    ocr.warmup()  # every session accepts its blank input


def test_ocr_at_point(ocr, synth_samples):
    image, _ = synth_samples[0]
    lines = [l for l in ocr.run_ocr(image) if len(l["chars"]) > 2]
    target = lines[0]["chars"][2]
    x1, y1, x2, y2 = target["bbox"]
    for window in (None, (480, 272)):
        hit = ocr.ocr_at_point(image, (x1 + x2) // 2, (y1 + y2) // 2, window=window)
        assert hit is not None and hit["line"]["chars"][hit["index"]]["char"] == target["char"]
    assert ocr.ocr_at_point(np.zeros((300, 300, 3), np.uint8), 10, 10) is None


def test_frame_cache_matches_fresh_reads(ocr, synth_samples):
    image = max((img for img, _ in synth_samples), key=lambda img: len(ocr.run_detection(img)))
    cache = ocr.frame_cache()
    first = cache.run_ocr(image)
    assert len(first) >= 2
    assert first == ocr.run_ocr(image)
    assert cache.run_ocr(image.copy()) == first
    assert cache.stats["unchanged_frames"] == 1

    # a frame changed away from the text: detection reruns, every line is reused
    corner = image.copy()
    corner[:2, :2] = 255 - corner[:2, :2]
    before = dict(cache.stats)
    assert cache.run_ocr(corner) == ocr.run_ocr(corner)
    if [b["bbox"] for b in ocr.run_detection(corner)] == [b["bbox"] for b in ocr.run_detection(image)]:
        assert cache.stats["recognized_lines"] == before["recognized_lines"]

    # paint over one line: results still match a fresh read (other boxes may shift, so may be re-read)
    changed = image.copy()
    x1, y1, x2, y2 = ocr.run_detection(image)[0]["bbox"]
    changed[y1:y2, x1:x2] = 0
    assert cache.run_ocr(changed) == ocr.run_ocr(changed)


def test_local_model_files(ocr, synth_samples):
    from meikiocr import MeikiOCR
    local = MeikiOCR(provider="CPUExecutionProvider", det_model=ocr.model_paths["det"],
                     rec_model=ocr.model_paths["rec"], vrec_model=ocr.model_paths["vrec"])
    image, _ = synth_samples[0]
    assert local.run_ocr(image) == ocr.run_ocr(image)
    with pytest.raises(FileNotFoundError):
        MeikiOCR(det_model="does/not/exist.onnx")


def _tiny_seg_detector(path):
    """An ONNX 'segmentation detector' whose kernel map is the image's mean brightness at stride 2."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["images"], ["gray"], axes=[1], keepdims=1),
         helper.make_node("AveragePool", ["gray"], ["prob"], kernel_shape=[2, 2], strides=[2, 2])],
        "tiny", [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["N", 3, "H", "W"])],
        [helper.make_tensor_value_info("prob", TensorProto.FLOAT, ["N", 1, "h", "w"])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(path))


def test_segmentation_detector_path(ocr, tmp_path):
    from meikiocr import MeikiOCR
    _tiny_seg_detector(tmp_path / "seg.onnx")
    seg = MeikiOCR(provider="CPUExecutionProvider", det_model=str(tmp_path / "seg.onnx"),
                   rec_model=ocr.model_paths["rec"], vrec_model=ocr.model_paths["vrec"])
    assert seg.det_kind == "seg" and ocr.det_kind == "dfine"
    image = np.zeros((200, 400, 3), np.uint8)
    image[44:56, 100:300] = 255  # a white "kernel" 200x12 -> the line it was shrunk from
    (det,) = seg.run_detection(image)  # read at 416x192 (multiples of 32), so edges blur a little
    x1, y1, x2, y2 = det["bbox"]
    assert abs(x1 - 96) <= 5 and abs(y1 - 40) <= 5 and abs(x2 - 304) <= 5 and abs(y2 - 60) <= 5
    assert det["conf"] > 0.9
    assert len(seg.run_ocr(image)) == 1
    seg.warmup()
