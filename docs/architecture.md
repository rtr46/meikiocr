# Architecture

All pipeline code is in `meikiocr/ocr.py`. Each public method follows a preprocess → inference → postprocess pattern built from `_`-prefixed helper methods.

```
image (BGR)
  │
  ├─ _preprocess_for_detection ──► _run_detection_inference ──► _postprocess_detection_results
  │                                                                      │
  │                                                    text_boxes, in reading order
  │                                                                      │
  │                                  split by aspect ratio (h > w → vertical)
  │                                     │                                 │
  │                          horizontal indices                   vertical indices
  │                                     │                                 │
  └──────────────► _process_recognition_pipeline (once per orientation) ◄─┘
                       │
                       ├─ _preprocess_for_recognition   (crop, resize, pad; split tall vertical lines)
                       ├─ _run_recognition_inference    (in chunks of max_batch_size)
                       └─ _postprocess_recognition_results
                              (map to image coordinates → pool segments → 1D NMS → sort → swapped-pair fix)
                              helpers: _map_char_box, _nms_1d, _fix_swapped_pairs
                       │
                       ▼
                 results[i] for each detection box i
```

## 1. Detection

**Preprocessing** (`_preprocess_for_detection`)

1. Compute `scale = min(960 / W, 544 / H)` so the image fits in 960x544 without changing its aspect ratio. Small images are scaled **up**.
2. Resize with bilinear interpolation.
3. Divide by 255 to get float32 values in [0, 1]. Channels stay in BGR order.
4. Put the result in the **top-left** corner of a zero-filled 544x960 canvas. Padding goes on the right or bottom only.
5. Transpose to NCHW: `(1, 3, 544, 960)`.

**Inference** (`_run_detection_inference`). The model takes two inputs: the image tensor and a target size of `[960 / scale, 544 / scale]` (int64). That target size is the padded canvas expressed in original-image pixels, so the model returns boxes directly in original-image coordinates.

**Postprocessing** (`_postprocess_detection_results`)

- The model returns `(labels, boxes, scores)`. Labels are ignored, since there is only one class (text line).
- Keep boxes with `score > det_threshold`.
- Clamp them to the image bounds and cast to int32.
- Drop duplicates (module-level `_suppress_contained_boxes`): the detector sometimes returns the same line twice, as a near-copy or as a fragment inside the full box. Visiting boxes largest first, a box is dropped when more than 80% of its area (`DET_CONTAINMENT_THRESHOLD`) lies inside an already kept box of about the same thickness (shorter side less than 1.5x its own, `DET_THICKNESS_RATIO`). A much thicker box is a bad detection spanning several lines, and the real line inside it is kept.
- Sort into reading order (module-level `_reading_order`, ported from Firefly): a box taller than wide is a column. Columns that overlap vertically and stand less than 1.5 column widths apart form a block, read right to left. Rows and blocks are placed by their top edge, then their left edge.

### Segmentation detector

A detector model with a single 4-D output (`det_model=`, e.g. one exported by `training/det/export.py`) is a segmentation detector (`self.det_kind == 'seg'`). `run_detection` then takes `_run_seg_detection`:

1. Scale the screen so its long side is at most 1600 (`DET_SEG_MAX_SIDE`); a screen whose long side is under 960 (`DET_SEG_MIN_SIDE`) is enlarged to 960, so a small window's 8 px text reaches the detector at ~14 px. Both sides are rounded to multiples of 32 (`_seg_input_size`). Area interpolation when shrinking. No letterbox and no box limit.
2. The model returns the text-kernel probability map `[1, 1, H/stride, W/stride]`: each line shrunk by 0.2 of its thickness per side (`SEG_SHRINK`).
3. `_boxes_from_text_map`: cells above 0.3 (`SEG_BIN_THRESHOLD`) form 4-connected components; components under 2 cells (`SEG_MIN_AREA`) or with a mean probability under `det_threshold` are dropped. The default threshold for a seg detector is 0.7 (`SEG_CONF_THRESHOLD`; D-FINE's is 0.5, `DET_CONF_THRESHOLD`): on the validation sets it scores the same F1 as 0.5-0.6 with 20-40% fewer false boxes on game art and UI.
4. `_split_bands`: rows of dense dialogue sit so close that their kernels touch, and one component spans several lines. A component is cut across its rows (a taller one across its columns) at every row whose summed probability is under 0.65 (`SEG_SPLIT_FRAC`) of the fullest row on each side of it. Bands thinner than a third of the thickest are edge noise and dropped. Each piece is checked against the area and threshold again, grown back by `_unshrink` (each side by kernel thickness x 0.2 / 0.6) and mapped to image pixels.
5. `_merge_row_fragments`: faint or dithered glyphs leave holes that break one line into pieces. Two horizontal boxes that share 60% of the shorter one's height (`SEG_MERGE_OVERLAP`) and lie at most half a line height apart (`SEG_MERGE_GAP`) are joined, and two vertical boxes likewise along the column.
6. `_suppress_contained_boxes` and `_reading_order` as above.

In recognition, a seg detector's vertical boxes are cropped a little narrower and further left (`_vrec_crop_box`, `VREC_SEG_CROP`), the geometry the vertical recognizer reads best (see [benchmark.md](benchmark.md#segmentation-detector)). The boxes `run_detection` returns are not changed. A vertical model can override the adjustment with the ONNX custom metadata `meikiocr.vrec_seg_crop` (`"x1,x2"`). The students from `training/rec/` set it to `0,0`: they're trained on seg-detector boxes as they are, and the shift costs them (synth-v2 vertical CER 0.080 without it, 0.102 with it, at 5k iterations).

## 2. Orientation split

In `run_ocr`, each box with `h > w` is **vertical** and the rest are **horizontal**. Square boxes count as horizontal. Boxes with zero or negative width or height are skipped and keep an empty result. Each group goes through `_process_recognition_pipeline` separately, because the two orientations use different models and input shapes.

`results` is allocated up front with one empty entry per detection box and filled in place by index, so output order always matches detection order.

## 3. Recognition preprocessing

`_preprocess_for_recognition` crops `image[y1:y2, x1:x2]` for each box and builds three parallel lists:

- `tensors`: model inputs, normalized to [0, 1], in CHW layout
- `valid_indices`: the detection-box index each tensor came from
- `crop_metadata`: `orig_bbox` (the region of the image this tensor covers), plus `effective_w` and `effective_h` (the size of the real content inside the padded tensor)

Crops are resized with bicubic interpolation when enlarged and bilinear when shrunk (`_crop_interpolation`). Small text is nearly always enlarged (a 10 px line becomes 32 px), and bicubic keeps its strokes sharper: on synth-v2 it lowered line CER from 0.191 to 0.183, and small-text CER from 0.270 to 0.257.

### Horizontal lines (model input 960 wide x 32 tall)

1. A line wider than 40 line-heights (`HREC_MAX_CHARS`; the model reports at most 48 characters) is cut into equal pieces of at most that width, each overlapping its neighbours by half a line-height (`HREC_OVERLAP`), planned by the module-level `_plan_horizontal_segments(x1, x2, line_h)`. Shorter lines are one piece. The pieces share the line's index in `valid_indices`, and the 1D NMS below merges the characters read twice in an overlap, as for vertical segments.
2. Scale each piece to a height of 32 while keeping its aspect ratio.
3. If the resulting width is over 960, scale it down again to a width of 960. The height then shrinks below 32.
4. Pad on the right and bottom with zeros to 32x960.

### Vertical lines (model input 32 wide x 480 tall)

1. `scale = 32 / crop_width`. Compute the scaled height.
2. **Scaled height ≤ 320** (`VREC_MAX_CONTENT_HEIGHT`): a single tensor. Resize to 32 wide and pad the bottom to 480.
3. **Scaled height > 320:** split the column into overlapping segments (planned by the module-level `_plan_vertical_segments(y1, y2, scale)`):
   - Each segment is 320 pixels tall in scaled space (`VREC_MAX_CONTENT_HEIGHT`), well under the model's 480, so every segment has bottom padding. The vertical recognizer reads short inputs much better than ones filling its 480 pixels: splitting from 320 instead of 480 (with 420-pixel segments) cut vertical CER from 0.223 to 0.127 on synth and from 0.430 to 0.371 on synth-v2 (see [benchmark.md](benchmark.md)).
   - Segments start every 320 − 64 = 256 scaled pixels (`VREC_OVERLAP_PX = 64` of overlap).
   - A final segment is aligned to the bottom edge of the box (`y2 − segment height`), so the end of the column is always covered. It is skipped if it would start within one pixel of the previous segment.
   - Every segment gets its own tensor, `orig_bbox` set to the segment's region of the image, and `segment_idx`. All segments of a column share the column's index in `valid_indices`.

The overlap is there so a character cut in half at one segment boundary appears whole in the neighboring segment. The duplicates this creates are removed later by NMS.

### Batching

In `run_ocr`, the stacked tensors are sent to the model in chunks of `max_batch_size`, and the outputs are concatenated before postprocessing. The model's second input, `orig_target_sizes`, is always the fixed model size (`[960, 32]` or `[32, 480]`), so the predicted character boxes are in padded-tensor pixel coordinates.

## 4. Recognition postprocessing

`_postprocess_recognition_results` runs in two phases.

### Phase A: collect candidates

For every tensor and every predicted `(label, box, score)`:

1. Drop it if `score < rec_threshold`.
2. `char = chr(label)`. The label is the character's Unicode code point.
3. Drop it if it starts inside the padding (`x1 ≥ effective_w` for horizontal, `y1 ≥ effective_h` for vertical), and clip it to the content area.
4. Map the box back to image coordinates (module-level `_map_char_box(box, meta, is_vertical)`, which returns `None` for dropped boxes):
   - Horizontal: x is scaled by `crop_w / effective_w`, y by `crop_h / effective_h` (`effective_h` is 32 unless the line was too wide and got scaled down further).
   - Vertical: x is scaled by `crop_w / 32`, y by `crop_h / effective_h`. Boxes that collapse to zero height are dropped.
   - Add the offset of `orig_bbox`. For vertical segments, that is the segment's own top, so candidates from different segments land in a shared coordinate space.
5. Record the candidate together with its **interval** along the reading axis: `(x1, x2)` for horizontal, `(y1, y2)` for vertical.

Candidates are grouped by detection-box index, so all segments of a vertical column end up in one pool.

### Phase B: resolve overlaps (per line)

1. If `punct_conf_factor != 1.0`, multiply the confidence of every candidate whose Unicode category starts with `P` (punctuation) by that factor.
2. Sort candidates by confidence, highest first.
3. Greedy 1D non-maximum suppression (module-level `_nms_1d(candidates, threshold)`, which also does step 4): accept a candidate unless it overlaps an already accepted candidate by more than **30%** of the shorter of the two intervals (`X_OVERLAP_THRESHOLD` and `Y_OVERLAP_THRESHOLD`).
4. Sort the accepted characters along the reading axis.
5. Join them into `text`.

This one step does three jobs: it picks the most confident character where the model offers several alternatives for the same position, it removes duplicates from overlapping vertical segments, and it lets `punct_conf_factor` bias the choice between punctuation and other characters.

### 5. Swapped-pair correction

The module-level `_fix_swapped_pairs(text, chars)` fixes a known model error: certain two-kanji words come out in reverse order (for example `儡傀` instead of `傀儡`). `SWAPPED_PAIRS` maps each reversed form to the correct one. When a reversed form is found in `text`, it is replaced and the `char` values of the two matching `chars` entries are swapped. The boxes stay in place, so each box now holds the corrected character for that position.

Every occurrence of each pair in a line is fixed. To handle another word, add it to `SWAPPED_PAIRS`.

## ONNX Runtime session options

All three sessions are created with:

- `graph_optimization_level = ORT_ENABLE_ALL`
- `session.intra_op.allow_spinning = "0"` and `session.inter_op.allow_spinning = "0"`. Without these, idle ONNX Runtime worker threads busy-wait and use CPU between calls. This matters for the main use case: an OCR process kept running next to a game and called repeatedly.

## Model loading

`_get_model_path` first calls `hf_hub_download(..., local_files_only=True)` so a cached model loads without any network request. If that fails, it logs a warning and calls `hf_hub_download` again normally, which downloads the file (or re-raises the error). See [models.md](models.md).

## Tunable constants

All are module-level constants at the top of `ocr.py`:

| Constant | Value | Effect |
| --- | --- | --- |
| `INPUT_DET_WIDTH` / `INPUT_DET_HEIGHT` | 960 / 544 | Detection input size; must match the detection model |
| `INPUT_REC_WIDTH` / `INPUT_REC_HEIGHT` | 960 / 32 | Horizontal recognition input size; must match the model |
| `INPUT_VREC_WIDTH` / `INPUT_VREC_HEIGHT` | 32 / 480 | Vertical recognition input size; must match the model |
| `VREC_MAX_CONTENT_HEIGHT` | 320 | A vertical line taller than this (scaled) is split into segments of this height |
| `VREC_OVERLAP_PX` | 64 | Overlap between neighboring vertical segments, in scaled pixels |
| `DET_CONTAINMENT_THRESHOLD` / `DET_THICKNESS_RATIO` | 0.8 / 1.5 | A detected line box more than this fraction inside a larger one of similar thickness is dropped as a duplicate |
| `X_OVERLAP_THRESHOLD` / `Y_OVERLAP_THRESHOLD` | 0.3 | NMS overlap ratio for horizontal / vertical lines |
| `EPSILON` | 1e-6 | Prevents division by zero for zero-length intervals |
| `SWAPPED_PAIRS` | dict | Reversed-kanji-pair corrections |

Changing the `INPUT_*` sizes without swapping the model files will break inference.
