# ./tests/test_postprocess.py
"""Model-free unit tests for the pure pipeline helpers in meikiocr/ocr.py."""

import numpy as np
import pytest

from meikiocr.ocr import (
    INPUT_VREC_HEIGHT,
    INPUT_VREC_WIDTH,
    VREC_MAX_CONTENT_HEIGHT,
    VREC_OVERLAP_PX,
    _char_at_point,
    _choose_providers,
    _boxes_from_text_map,
    _split_bands,
    _merge_row_fragments,
    _clamp_region,
    _seg_input_size,
    _unshrink,
    _vrec_crop_box,
    _vrec_seg_crop,
    VREC_SEG_CROP,
    group_blocks,
    _fix_swapped_pairs,
    _map_char_box,
    _nms_1d,
    _plan_horizontal_segments,
    _plan_vertical_segments,
    _reading_order,
    _suppress_contained_boxes,
    _to_bgr,
)


def cand(char, conf, start, end):
    return {"char": char, "conf": conf, "interval": (start, end), "bbox": [start, 0, end, 10]}


# --- _nms_1d -------------------------------------------------------------------

class TestNms1d:
    def test_disjoint_all_kept_sorted_by_position(self):
        cands = [cand("b", 0.5, 20, 30), cand("a", 0.9, 0, 10), cand("c", 0.7, 40, 50)]
        assert [c["char"] for c in _nms_1d(cands, 0.3)] == ["a", "b", "c"]

    def test_heavy_overlap_keeps_higher_confidence(self):
        cands = [cand("x", 0.4, 0, 10), cand("y", 0.8, 2, 12)]
        assert [c["char"] for c in _nms_1d(cands, 0.3)] == ["y"]

    def test_small_overlap_keeps_both(self):
        # overlap 2px of 10px intervals = 0.2 <= 0.3
        cands = [cand("a", 0.9, 0, 10), cand("b", 0.8, 8, 18)]
        assert [c["char"] for c in _nms_1d(cands, 0.3)] == ["a", "b"]

    def test_overlap_measured_against_shorter_interval(self):
        # a small punctuation box fully inside a wide char box is suppressed,
        # even though its IoU with the wide box would be small
        cands = [cand("wide", 0.9, 0, 100), cand("dot", 0.5, 40, 45)]
        assert [c["char"] for c in _nms_1d(cands, 0.3)] == ["wide"]

    def test_touching_intervals_do_not_overlap(self):
        cands = [cand("a", 0.9, 0, 10), cand("b", 0.8, 10, 20)]
        assert len(_nms_1d(cands, 0.3)) == 2

    def test_empty(self):
        assert _nms_1d([], 0.3) == []


# --- _fix_swapped_pairs --------------------------------------------------------

def chars_of(text):
    return [{"char": c, "bbox": [i, 0, i + 1, 1], "conf": 1.0} for i, c in enumerate(text)]


class TestFixSwappedPairs:
    def test_swaps_text_and_chars(self):
        text, chars = _fix_swapped_pairs("それは談冗だ", chars_of("それは談冗だ"))
        assert text == "それは冗談だ"
        assert "".join(c["char"] for c in chars) == "それは冗談だ"
        # boxes stay in place; only the characters move
        assert [c["bbox"][0] for c in chars] == list(range(6))

    def test_no_match_is_unchanged(self):
        text, chars = _fix_swapped_pairs("冗談だ", chars_of("冗談だ"))
        assert text == "冗談だ"

    def test_every_occurrence_fixed(self):
        text, chars = _fix_swapped_pairs("談冗と談冗", chars_of("談冗と談冗"))
        assert text == "冗談と冗談"
        assert "".join(c["char"] for c in chars) == "冗談と冗談"

    def test_adjacent_occurrences_fixed(self):
        text, _ = _fix_swapped_pairs("談冗談冗", chars_of("談冗談冗"))
        assert text == "冗談冗談"


# --- _map_char_box -------------------------------------------------------------

class TestMapCharBoxHorizontal:
    # 200x32 crop at (100, 50): scale 1, so effective_w == crop width
    META = {"orig_bbox": [100, 50, 300, 82], "effective_w": 200, "effective_h": 32}

    def test_identity_scale(self):
        assert _map_char_box([10, 0, 20, 32], self.META, False) == [110, 50, 120, 82]

    def test_scaled_crop(self):
        # 400x64 crop scaled by 0.5 → effective_w 200; tensor px map back x2
        meta = {"orig_bbox": [0, 0, 400, 64], "effective_w": 200, "effective_h": 32}
        assert _map_char_box([10, 0, 20, 16], meta, False) == [20, 0, 40, 32]

    def test_box_starting_in_padding_dropped(self):
        assert _map_char_box([200, 0, 210, 32], self.META, False) is None

    def test_box_straddling_padding_clamped(self):
        assert _map_char_box([190, 0, 230, 32], self.META, False) == [290, 50, 300, 82]

    def test_over_wide_line_y_uses_effective_height(self):
        # A line scaled down to fit 960 px wide has content height < 32; a char
        # spanning that content must map back to the full crop height.
        meta = {"orig_bbox": [0, 0, 3840, 64], "effective_w": 960, "effective_h": 16}
        assert _map_char_box([0, 0, 10, 16], meta, False) == [0, 0, 40, 64]

    def test_y_clamped_to_content(self):
        meta = {"orig_bbox": [0, 0, 100, 32], "effective_w": 100, "effective_h": 16}
        assert _map_char_box([0, 4, 10, 30], meta, False) == [0, 8, 10, 32]


class TestMapCharBoxVertical:
    META = {"orig_bbox": [10, 100, 42, 580], "effective_w": INPUT_VREC_WIDTH, "effective_h": 480}

    def test_identity_scale(self):
        assert _map_char_box([0, 32, 32, 64], self.META, True) == [10, 132, 42, 164]

    def test_box_starting_in_padding_dropped(self):
        meta = dict(self.META, effective_h=300)
        assert _map_char_box([0, 300, 32, 330], meta, True) is None

    def test_zero_height_dropped(self):
        assert _map_char_box([0, 32, 32, 32.5], self.META, True) is None


# --- _plan_vertical_segments ---------------------------------------------------

class TestPlanVerticalSegments:
    def test_short_column_not_split(self):
        starts, seg_h, max_h = _plan_vertical_segments(10, 300, 1.0)
        assert starts == [10] and seg_h == 290 and max_h == INPUT_VREC_HEIGHT

    def test_exactly_content_height_not_split(self):
        starts, _, _ = _plan_vertical_segments(0, VREC_MAX_CONTENT_HEIGHT, 1.0)
        assert starts == [0]

    def test_just_over_content_height_split(self):
        starts, _, _ = _plan_vertical_segments(0, VREC_MAX_CONTENT_HEIGHT + 2, 1.0)
        assert len(starts) == 2

    def test_known_split(self):
        starts, seg_h, max_h = _plan_vertical_segments(0, 1000, 1.0)
        assert seg_h == VREC_MAX_CONTENT_HEIGHT and max_h == VREC_MAX_CONTENT_HEIGHT
        stride = VREC_MAX_CONTENT_HEIGHT - VREC_OVERLAP_PX
        full = [k * stride for k in range(10) if k * stride + VREC_MAX_CONTENT_HEIGHT < 1000]
        assert starts == full + [1000 - VREC_MAX_CONTENT_HEIGHT]

    @pytest.mark.parametrize("y1,y2,scale", [
        (0, 481, 1.0), (0, 1000, 1.0), (37, 2900, 0.5), (5, 3000, 1.3), (0, 777, 0.62),
    ])
    def test_segments_cover_column_with_overlap(self, y1, y2, scale):
        starts, seg_h, _ = _plan_vertical_segments(y1, y2, scale)
        assert len(starts) >= 2
        assert starts[0] == y1
        assert starts[-1] + seg_h == pytest.approx(y2)
        for a, b in zip(starts, starts[1:]):
            assert b > a
            overlap_model_px = (a + seg_h - b) * scale
            assert overlap_model_px >= VREC_OVERLAP_PX - 1e-6


# --- _choose_providers -----------------------------------------------------------

class TestChooseProviders:
    CPU_ONLY = ["AzureExecutionProvider", "CPUExecutionProvider"]
    WITH_CUDA = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def test_requested_available(self, caplog):
        assert _choose_providers("CPUExecutionProvider", self.WITH_CUDA) == ["CPUExecutionProvider"]
        assert not caplog.records

    def test_auto_prefers_cuda(self):
        assert _choose_providers(None, self.WITH_CUDA) == ["CUDAExecutionProvider"]
        assert _choose_providers(None, self.CPU_ONLY) == ["CPUExecutionProvider"]

    def test_unavailable_request_warns_and_falls_back(self, caplog):
        assert _choose_providers("CUDAExecutionProvider", self.CPU_ONLY) == ["CPUExecutionProvider"]
        assert any("CUDAExecutionProvider" in r.getMessage() and r.levelname == "WARNING"
                   for r in caplog.records)

    def test_no_known_provider_uses_all(self):
        assert _choose_providers(None, ["FooExecutionProvider"]) == ["FooExecutionProvider"]


# --- _to_bgr -------------------------------------------------------------------------

class TestToBgr:
    def test_bgr_passthrough(self):
        img = np.zeros((4, 5, 3), np.uint8)
        assert _to_bgr(img) is img

    @pytest.mark.parametrize("shape", [(4, 5), (4, 5, 1)])
    def test_gray(self, shape):
        img = np.full(shape, 77, np.uint8)
        out = _to_bgr(img)
        assert out.shape == (4, 5, 3) and (out == 77).all()

    def test_bgra_drops_alpha(self):
        img = np.zeros((4, 5, 4), np.uint8)
        img[..., 0], img[..., 1], img[..., 2], img[..., 3] = 10, 20, 30, 0
        out = _to_bgr(img)
        assert out.shape == (4, 5, 3) and out[0, 0].tolist() == [10, 20, 30]

    def test_bad_shape(self):
        with pytest.raises(ValueError):
            _to_bgr(np.zeros((4, 5, 2), np.uint8))


# --- _suppress_contained_boxes -----------------------------------------------------

def det(bbox, conf=0.9):
    return {"bbox": bbox, "conf": conf}


class TestSuppressContainedBoxes:
    def test_exact_duplicate_keeps_higher_confidence(self):
        boxes = [det([509, 66, 537, 390], 0.53), det([509, 66, 537, 390], 0.84)]
        assert _suppress_contained_boxes(boxes) == [boxes[1]]

    def test_near_duplicate_column(self):
        boxes = [det([802, 103, 821, 434], 0.83), det([801, 104, 822, 434], 0.76)]
        assert len(_suppress_contained_boxes(boxes)) == 1

    def test_fragment_inside_full_line_dropped(self):
        full, frag = det([454, 50, 477, 414], 0.57), det([454, 51, 475, 138], 0.78)
        assert _suppress_contained_boxes([frag, full]) == [full]

    def test_line_inside_box_spanning_two_columns_kept(self):
        # a bad box across two columns must not swallow a real column
        boxes = [det([1063, 42, 1098, 509]), det([1018, 6, 1093, 483])]
        assert _suppress_contained_boxes(boxes) == boxes

    def test_neighbouring_columns_kept(self):
        boxes = [det([1333, 977, 1360, 1196]), det([1319, 980, 1340, 1123])]
        assert _suppress_contained_boxes(boxes) == boxes

    def test_order_preserved(self):
        boxes = [det([0, 50, 100, 60]), det([0, 0, 100, 10]), det([0, 0, 50, 10])]
        assert _suppress_contained_boxes(boxes) == boxes[:2]

    def test_empty(self):
        assert _suppress_contained_boxes([]) == []


# --- _reading_order ------------------------------------------------------------------

def order(boxes):
    return [b["bbox"] for b in _reading_order([det(b) for b in boxes])]


class TestReadingOrder:
    def test_rows_top_to_bottom_then_left_to_right(self):
        assert order([[0, 50, 100, 60], [200, 0, 300, 10], [0, 0, 100, 10]]) ==             [[0, 0, 100, 10], [200, 0, 300, 10], [0, 50, 100, 60]]

    def test_column_block_right_to_left(self):
        # top edges differ: top-edge order would interleave the columns
        cols = [[0, 12, 20, 300], [30, 5, 50, 300], [60, 10, 80, 200]]
        assert order(cols) == [cols[2], cols[1], cols[0]]

    def test_block_placed_among_rows_by_top(self):
        title, col_a, col_b, footer = [0, 0, 300, 20], [200, 40, 220, 300], [170, 45, 190, 300], [0, 400, 300, 420]
        assert order([footer, col_b, title, col_a]) == [title, col_a, col_b, footer]

    def test_distant_columns_are_separate_blocks(self):
        left, right = [0, 100, 20, 300], [500, 0, 520, 300]
        # not one block: placed by their own tops (right one is higher)
        assert order([left, right]) == [right, left]


# --- _clamp_region ---------------------------------------------------------------------

class TestClampRegion:
    def test_inside(self):
        assert _clamp_region((10, 20, 110, 70), 200, 100) == (10, 20, 110, 70)

    def test_clamped_to_image(self):
        assert _clamp_region((-5, -5, 300.4, 99.6), 200, 100) == (0, 0, 200, 100)

    @pytest.mark.parametrize("region", [(50, 10, 50, 20), (250, 0, 300, 50), (10, 20, 5, 30)])
    def test_empty_raises(self, region):
        with pytest.raises(ValueError):
            _clamp_region(region, 200, 100)


# --- _char_at_point ----------------------------------------------------------------------

def line_of(boxes, vertical=False):
    return {"text": "x" * len(boxes), "is_vertical": vertical,
            "chars": [{"char": "x", "bbox": b, "conf": 1.0} for b in boxes]}


class TestCharAtPoint:
    ROW = line_of([[0, 0, 10, 10], [12, 0, 22, 10], [24, 0, 34, 10]])
    COL = line_of([[100, 0, 110, 10], [100, 12, 110, 22]], vertical=True)

    def test_inside_char(self):
        assert _char_at_point([self.ROW, self.COL], 15, 5) == (0, 1)
        assert _char_at_point([self.ROW, self.COL], 105, 20) == (1, 1)

    def test_gap_between_chars_snaps_to_nearest(self):
        assert _char_at_point([self.ROW], 11, 5) == (0, 0)
        assert _char_at_point([self.COL], 105, 11.9) == (0, 1)  # nearer the second char

    def test_outside_every_line(self):
        assert _char_at_point([self.ROW, self.COL], 50, 50) is None
        assert _char_at_point([], 0, 0) is None

    def test_smallest_containing_char_wins(self):
        big = line_of([[0, 0, 100, 100]])
        small = line_of([[40, 40, 60, 60]])
        assert _char_at_point([big, small], 50, 50) == (1, 0)


# --- _plan_horizontal_segments ---------------------------------------------------------

class TestPlanHorizontalSegments:
    def test_short_line_whole(self):
        assert _plan_horizontal_segments(10, 410, 10, max_chars=40) == [(10, 410)]

    def test_disabled(self):
        assert _plan_horizontal_segments(0, 5000, 10, max_chars=0) == [(0, 5000)]

    @pytest.mark.parametrize("x1,x2,h", [(0, 401, 10), (7, 2000, 12), (100, 3000, 31), (0, 900, 20)])
    def test_pieces_cover_line_with_overlap(self, x1, x2, h):
        pieces = _plan_horizontal_segments(x1, x2, h, max_chars=40, overlap=0.5)
        if x2 - x1 <= 40 * h:
            assert pieces == [(x1, x2)]
            return
        assert pieces[0][0] == x1 and pieces[-1][1] == x2
        for (a1, a2), (b1, b2) in zip(pieces, pieces[1:]):
            assert b1 > a1 and a2 - b1 >= h  # neighbours overlap by about one line-height (0.5 each side)
        for a1, a2 in pieces:
            assert a2 - a1 <= 40 * h + h + 2  # at most max_chars plus the overlap


# --- group_blocks --------------------------------------------------------------------------

def text_line(text, box, vertical=False):
    x1, y1, x2, y2 = box
    n = len(text)
    if vertical:
        step = (y2 - y1) / n
        chars = [[x1, int(y1 + k * step), x2, int(y1 + (k + 1) * step)] for k in range(n)]
    else:
        step = (x2 - x1) / n
        chars = [[int(x1 + k * step), y1, int(x1 + (k + 1) * step), y2] for k in range(n)]
    return {"text": text, "is_vertical": vertical, "chars": [{"char": c, "bbox": b, "conf": 1.0} for c, b in zip(text, chars)]}


class TestGroupBlocks:
    def test_wrapped_dialogue_rows_join(self):
        results = [text_line("ab", [100, 100, 300, 120]), text_line("cd", [100, 128, 250, 148]),
                   text_line("menu", [100, 400, 200, 420])]
        blocks = group_blocks(results)
        assert [b["lines"] for b in blocks] == [[0, 1], [2]]
        assert blocks[0]["text"] == "abcd" and blocks[0]["bbox"] == [100, 100, 300, 148]
        assert blocks[0]["is_vertical"] is False

    def test_rows_side_by_side_stay_apart(self):
        results = [text_line("ab", [0, 0, 100, 20]), text_line("cd", [300, 0, 400, 20])]
        assert [b["lines"] for b in group_blocks(results)] == [[0], [1]]

    def test_pieces_of_one_row_join(self):
        # words of one row detected as separate boxes, a word-gap apart
        results = [text_line("ab", [0, 0, 60, 20]), text_line("cd", [85, 1, 150, 21])]
        assert [b["lines"] for b in group_blocks(results)] == [[0, 1]]

    def test_column_broken_in_two_joins(self):
        results = [text_line("ab", [100, 140, 114, 172], True), text_line("cdef", [100, 189, 116, 290], True)]
        assert [b["lines"] for b in group_blocks(results)] == [[0, 1]]

    def test_loosely_spaced_columns_join(self):
        # ink is narrower than the font size, so the measured gap exceeds the width
        results = [text_line("ab", [1029, 312, 1047, 392], True), text_line("cd", [988, 310, 1007, 461], True)]
        assert len(group_blocks(results)) == 1

    def test_different_sizes_stay_apart(self):
        results = [text_line("TITLE", [0, 0, 400, 60]), text_line("small", [0, 64, 200, 80])]
        assert len(group_blocks(results)) == 2

    def test_columns_join(self):
        results = [text_line("abc", [200, 0, 220, 300], True), text_line("de", [170, 0, 190, 200], True)]
        blocks = group_blocks(results)
        assert [b["lines"] for b in blocks] == [[0, 1]] and blocks[0]["is_vertical"] is True

    def test_empty_lines_skipped(self):
        results = [{"text": "", "chars": [], "is_vertical": False}, text_line("ab", [0, 0, 40, 20])]
        assert [b["lines"] for b in group_blocks(results)] == [[1]]


# --- segmentation detector postprocessing ---------------------------------------------

class TestUnshrink:
    def test_inverts_the_training_shrink(self):
        # a 100x20 line shrunk by 0.2*20 = 4 px per side is 92x12; growing it back restores it
        assert _unshrink(4, 4, 96, 16, shrink=0.2) == pytest.approx((0, 0, 100, 20))


class TestBoxesFromTextMap:
    def test_two_lines(self):
        prob = np.zeros((50, 100), np.float32)
        prob[4:7, 10:60] = 0.9     # a kernel 50x3 cells
        prob[20:23, 10:40] = 0.8
        boxes = _boxes_from_text_map(prob, 2.0, 2.0, 200, 100)
        assert len(boxes) == 2
        a = boxes[0]["bbox"]
        # kernel x 10..60, y 4..7 (cells), grown by 3*0.2/0.6 = 1 cell per side, times 2 px per cell
        assert a == [18, 6, 122, 16]
        assert boxes[0]["conf"] == pytest.approx(0.9) and boxes[1]["conf"] == pytest.approx(0.8)

    def test_low_confidence_and_tiny_components_dropped(self):
        prob = np.zeros((20, 20), np.float32)
        prob[2:4, 2:10] = 0.4      # mean 0.4 < conf_threshold
        prob[10, 10] = 0.99        # 1 cell < min_area
        assert _boxes_from_text_map(prob, 1.0, 1.0, 20, 20, conf_threshold=0.5) == []

    def test_clamped_to_image(self):
        prob = np.zeros((10, 10), np.float32)
        prob[0:2, 0:10] = 1.0
        (box,) = _boxes_from_text_map(prob, 4.0, 4.0, 40, 40)
        assert box["bbox"][0] == 0 and box["bbox"][1] == 0 and box["bbox"][2] == 40

    def test_empty(self):
        assert _boxes_from_text_map(np.zeros((8, 8), np.float32), 1, 1, 8, 8) == []


class TestSegInputSize:
    def test_screen_at_min_side_not_resized(self):
        assert _seg_input_size(960, 544, 1280) == (960, 544)

    def test_small_screen_enlarged_to_min_side(self):
        assert _seg_input_size(535, 400, 1600) == (960, 704)   # a tiny window's 8 px text becomes ~14 px
        assert _seg_input_size(535, 400, 1600, min_side=0) == (544, 384)

    def test_large_screen_scaled_to_max_side(self):
        assert _seg_input_size(2560, 1440, 1280) == (1280, 704)

    def test_multiple_of_32(self):
        w, h = _seg_input_size(1366, 768, 1600)
        assert w % 32 == 0 and h % 32 == 0


class TestVrecCropBox:
    def test_narrows_and_shifts_left(self):
        assert _vrec_crop_box([100, 10, 200, 500], adjust=(-0.07, -0.17)) == [93, 10, 183, 500]

    def test_clamped_at_left_edge(self):
        assert _vrec_crop_box([2, 0, 52, 300], adjust=(-0.1, -0.2))[0] == 0

    def test_degenerate_box_unchanged(self):
        assert _vrec_crop_box([10, 0, 11, 30], adjust=(0.0, -1.0)) == [10, 0, 11, 30]


class TestVrecSegCrop:
    def test_default_without_metadata(self):
        assert _vrec_seg_crop({}) == VREC_SEG_CROP and _vrec_seg_crop(None) == VREC_SEG_CROP

    def test_model_states_its_own(self):
        assert _vrec_seg_crop({"meikiocr.vrec_seg_crop": "0,0"}) == (0.0, 0.0)
        assert _vrec_seg_crop({"meikiocr.vrec_seg_crop": "-0.1, 0.05"}) == (-0.1, 0.05)

    def test_malformed_falls_back(self):
        assert _vrec_seg_crop({"meikiocr.vrec_seg_crop": "left"}) == VREC_SEG_CROP



class TestSplitBands:
    def test_rows_bridged_at_one_end_are_split(self):
        prob = np.zeros((40, 100), np.float32)
        prob[4:8, 10:90] = 0.9     # row 1
        prob[11:15, 10:90] = 0.9   # row 2, 3 cells below
        prob[8:11, 10:13] = 0.9    # a bridge at the left end joins them into one component
        boxes = _boxes_from_text_map(prob, 1.0, 1.0, 100, 40)
        assert len(boxes) == 2
        assert boxes[0]["bbox"][3] <= boxes[1]["bbox"][1] + 3   # one above the other, not one block
        assert len(_boxes_from_text_map(prob, 1.0, 1.0, 100, 40, split_frac=0)) == 1

    def test_a_single_line_is_not_split(self):
        region = np.zeros((6, 50), bool)
        region[1:5, :] = True
        region[0, 10:14] = True    # a ragged top edge (a tall glyph) is not a gap
        assert _split_bands(region) == [(0, 6, 0, 50)]

    def test_rows_that_touch_split_at_the_valley(self):
        prob = np.zeros((30, 100), np.float32)
        prob[4:10, 10:90] = 1.0
        prob[10, 10:90] = 0.32     # the rows touch: the dip stays above the binarization threshold
        prob[11:17, 10:90] = 0.7   # a fainter second row
        boxes = _boxes_from_text_map(prob, 1.0, 1.0, 100, 30)
        assert len(boxes) == 2

    def test_columns_split_across(self):
        region = np.zeros((60, 12), bool)
        region[:, 0:4] = True
        region[:, 7:11] = True
        region[0:2, 4:7] = True    # bridged at the top
        assert [(c0, c1) for _, _, c0, c1 in _split_bands(region)] == [(0, 4), (7, 11)]



class TestMergeRowFragments:
    def test_pieces_of_one_row_are_joined(self):
        boxes = [{"bbox": [255, 301, 427, 315], "conf": 0.7}, {"bbox": [422, 298, 516, 318], "conf": 0.7},
                 {"bbox": [532, 298, 584, 318], "conf": 0.6}]
        merged = _merge_row_fragments(boxes)
        assert [b["bbox"] for b in merged] == [[255, 298, 516, 318], [532, 298, 584, 318]]
        assert merged[0]["conf"] == 0.7
        # a piece a line height away (a fainter glyph between) is joined only with a wider gap
        assert [b["bbox"] for b in _merge_row_fragments(boxes, gap=1.0)] == [[255, 298, 584, 318]]

    def test_rows_above_each_other_stay_apart(self):
        boxes = [{"bbox": [250, 300, 870, 324], "conf": 0.9}, {"bbox": [250, 322, 870, 346], "conf": 0.9}]
        assert len(_merge_row_fragments(boxes)) == 2

    def test_distant_items_on_a_row_stay_apart(self):
        boxes = [{"bbox": [0, 0, 100, 20], "conf": 0.9}, {"bbox": [115, 0, 200, 20], "conf": 0.9}]
        assert len(_merge_row_fragments(boxes)) == 2   # 15 px apart: more than half the 20 px line height
        assert len(_merge_row_fragments(boxes, gap=1.0)) == 1

    def test_a_row_and_a_column_are_not_joined(self):
        boxes = [{"bbox": [0, 0, 100, 20], "conf": 0.9}, {"bbox": [102, 0, 122, 200], "conf": 0.9}]
        assert len(_merge_row_fragments(boxes)) == 2

    def test_pieces_of_one_column_are_joined(self):
        boxes = [{"bbox": [10, 0, 30, 100], "conf": 0.9}, {"bbox": [11, 105, 30, 200], "conf": 0.9}]
        assert [b["bbox"] for b in _merge_row_fragments(boxes)] == [[10, 0, 30, 200]]


def test_furigana_lines():
    from meikiocr.ocr import _furigana_lines
    line = {"text": "久しいな小僧", "bbox": [420, 520, 580, 545], "is_vertical": False}
    lines = [line,
             {"text": "ひさ", "bbox": [422, 506, 440, 517], "is_vertical": False},       # over 久: furigana
             {"text": "こぞう", "bbox": [515, 506, 548, 517], "is_vertical": False},     # over 小僧: furigana
             {"text": "はい", "bbox": [420, 490, 470, 515], "is_vertical": False},       # as thick as the line: a label
             {"text": "ここ", "bbox": [800, 506, 830, 517], "is_vertical": False},       # beside no line
             {"text": "小僧", "bbox": [450, 506, 480, 517], "is_vertical": False}]       # kanji: not furigana
    assert _furigana_lines(lines) == {1, 2}
    # on a vertical line, furigana sits to its right
    col = {"text": "我らに御加護を", "bbox": [500, 100, 530, 400], "is_vertical": True}
    assert _furigana_lines([col, {"text": "われ", "bbox": [531, 110, 545, 140], "is_vertical": True},
                            {"text": "われ", "bbox": [470, 110, 484, 140], "is_vertical": True}]) == {1}
    # kana lines over a kana line aren't furigana
    assert _furigana_lines([{"text": "ありがとう", "bbox": [0, 100, 200, 130], "is_vertical": False},
                            {"text": "ひさ", "bbox": [10, 85, 40, 98], "is_vertical": False}]) == set()
