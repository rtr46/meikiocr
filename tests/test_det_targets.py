# ./tests/test_det_targets.py
"""Detector training targets (training/det/data.py) must round-trip through the pipeline's postprocessing."""

import pytest

from data import crop_boxes, kernel_targets
from meikiocr.ocr import _boxes_from_text_map


@pytest.mark.parametrize("stride", [2, 4])
@pytest.mark.parametrize("box", [(40, 30, 400, 60), (100, 100, 124, 400), (10, 10, 200, 22), (300, 50, 340, 60)])
def test_kernel_round_trips_to_the_box(stride, box):
    kernel, mask = kernel_targets([box], 640, 480, stride)
    assert mask.all()
    (found,) = _boxes_from_text_map(kernel, stride, stride, 640, 480, conf_threshold=0.5, min_area=1)
    for got, want in zip(found["bbox"], box):
        assert abs(got - want) <= 1.5 * stride


def test_adjacent_lines_stay_separate():
    # two 12 px rows with a 3 px gap (0.25 of the size), at stride 2
    boxes = [(0, 0, 300, 12), (0, 15, 300, 27)]
    kernel, _ = kernel_targets(boxes, 320, 32, 2)
    assert len(_boxes_from_text_map(kernel, 2, 2, 320, 32, min_area=1)) == 2


def test_tiny_text_still_marks_a_cell():
    kernel, _ = kernel_targets([(50, 50, 80, 53)], 128, 128, 4)
    assert kernel.sum() >= 1


def test_ignored_boxes_masked():
    kernel, mask = kernel_targets([], 64, 64, 2, ignore=[(0, 0, 20, 10)])
    assert mask[:5, :10].sum() == 0 and mask.sum() > 0 and kernel.sum() == 0


def test_crop_boxes():
    kept, ignored = crop_boxes([(10, 10, 110, 30), (90, 10, 300, 30), (500, 500, 600, 520)], 0, 0, 200, 200)
    assert kept == [(10, 10, 110, 30)]
    assert ignored == [(90, 10, 200, 30)]  # only ~52% inside the crop


def test_negatives_weigh_more_but_stay_background():
    kernel, mask = kernel_targets([(0, 0, 40, 20)], 64, 64, 2, ignore=[(0, 40, 20, 50)],
                                  negatives=[(30, 0, 64, 50)], neg_weight=3.0)
    assert mask[30:, 20:].max() == 1.0                   # outside any negative
    assert (mask[2:8, 25:32] == 3.0).all()               # a negative's background cells weigh more
    assert (mask[kernel > 0] == 1.0).all()               # the line's kernel cells inside it keep weight 1
    assert mask[20:25, 0:10].sum() == 0                  # an ignore region stays masked inside a negative
    plain, plain_mask = kernel_targets([(0, 0, 40, 20)], 64, 64, 2)
    assert (plain == kernel).all() and plain_mask.min() == plain_mask.max() == 1.0
