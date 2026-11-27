# Python API reference

```python
from meikiocr import MeikiOCR
```

`MeikiOCR` is the only public class. Images are always **OpenCV-style NumPy arrays**: `uint8`, shape `(H, W, 3)`, **BGR** channel order, as returned by `cv2.imread(path, cv2.IMREAD_COLOR)`. Grayscale (`(H, W)` or `(H, W, 1)`) and BGRA (`(H, W, 4)`) arrays are also accepted and converted to BGR (alpha is dropped, not composited). Other shapes raise `ValueError`.

Coordinates in results are integer pixels in the input image's coordinate space, as `[x1, y1, x2, y2]` with `(x1, y1)` the top-left corner.

## `MeikiOCR(provider=None, max_batch_size=8, warmup=False, det_model=None, rec_model=None, vrec_model=None)`

Loads the three ONNX models and creates one ONNX Runtime session for each. This is the expensive step (model download on first use, then session creation), so create one instance and reuse it.

| Parameter | Meaning |
| --- | --- |
| `provider` | Name of an ONNX Runtime execution provider. Used only if it is in `onnxruntime.get_available_providers()`; otherwise a warning is logged (logger `meikiocr.ocr`) and it is ignored. |
| `max_batch_size` | Maximum number of line crops sent to the recognition model in one inference call. Lower it to reduce peak memory use, raise it for throughput on GPUs. Only `run_ocr` uses it. |
| `det_model`, `rec_model`, `vrec_model` | Paths to local ONNX files used instead of the Hugging Face detector, horizontal recognizer and vertical recognizer (for example an experimental, quantized or trained model). A recognizer must keep the original model's inputs and outputs. A detector must either do the same or be a segmentation detector (one 4-D output; see [models.md](models.md#inputs-and-outputs)), which is detected automatically (`det_kind` attribute: `'dfine'` or `'seg'`). A missing file raises `FileNotFoundError`. The paths in use are in the `model_paths` attribute. |
| `warmup` | Run each model once on a blank input during construction (also available as the `warmup()` method), so the first real call isn't slowed by ONNX Runtime's lazy initialization. On the CPU this saves little (~15 ms measured); it matters more on GPU providers. |

**Provider selection order:** the requested `provider` if available, then `CUDAExecutionProvider`, then `CPUExecutionProvider`, then whatever providers ONNX Runtime reports. Only one provider is passed to each session.

**Attributes set after construction:**

| Attribute | Meaning |
| --- | --- |
| `active_provider` | Provider the detection session actually uses (for example `"CPUExecutionProvider"`) |
| `max_batch_size` | As passed in |
| `det_session`, `rec_session`, `vrec_session` | The underlying `onnxruntime.InferenceSession` objects (detection, horizontal recognition, vertical recognition) |

**Side effects:** calls `onnxruntime.set_default_logger_severity(3)`, which silences ONNX Runtime warnings for the **whole process**, not just this instance.

**Errors:** raises whatever `huggingface_hub.hf_hub_download` raises if a model is neither cached nor downloadable, or whatever ONNX Runtime raises if a session cannot be created.

## `run_ocr(image, det_threshold=None, rec_threshold=0.1, punct_conf_factor=1.0, region=None)`

Runs the full pipeline: detection, then recognition of every detected line.

| Parameter | Meaning |
| --- | --- |
| `image` | BGR image array |
| `det_threshold` | Minimum detection score for a line box to be kept (strictly greater than for the upstream detector). `None` uses the detector's own default: 0.5 for the upstream D-FINE detector, 0.7 for a segmentation detector (its score is the mean kernel probability, a different scale) |
| `rec_threshold` | Minimum score for a character candidate (candidates below it are discarded) |
| `punct_conf_factor` | Multiplier for the confidence of punctuation characters (Unicode category `P*`) before overlap resolution. `< 1.0` makes punctuation lose ties to overlapping letters or kana. The adjusted confidence is the one reported in the output. |
| `region` | Optional `(x1, y1, x2, y2)` in image pixels: read only this part of the image. It's cropped **before** detection, and the upstream detector always works at 960x544, so text in a small region is detected at a higher effective resolution (useful for a pop-up dictionary reading around the cursor). A segmentation detector reads the region at its own size (up to 1600 px; a region smaller than 960 px is enlarged to 960, like any small screen). The region is clamped to the image; one with no area raises `ValueError`. Returned boxes are in full-image coordinates. |

**Returns:** a list of line dicts, one per detected box, in reading order (rows top to bottom, blocks of vertical columns right to left). See [output-format.md](output-format.md). Returns `[]` if nothing is detected. A detected box can still produce a line with empty `text` (for example a zero-size box or one where no character passed the threshold); filter on `line["text"]` if you only want lines with text.

## `ocr_at_point(image, x, y, window=None, **kwargs)`

Reads the text line under a point, such as a pop-up dictionary's cursor. `kwargs` are `run_ocr`'s thresholds. With `window=(width, height)`, only a window of that size centred on the point (shifted to stay inside the image) is read, via `region`; that helps detect small text on large screens, at some cost to large text (see [benchmark.md](benchmark.md)). A line that crosses the window's edge is read only up to the edge.

**Returns:** `{"line": <line dict>, "index": i}`, where `line["chars"][i]` is the character under the point, or `None` if no line is there. A character box containing the point wins (the smallest, if several do). In a gap between characters, the nearest character along the reading axis of the line whose box contains the point is used.

## `frame_cache()` and `FrameCache`

`ocr.frame_cache()` (or `FrameCache(ocr)`) wraps an instance for repeated reads of a mostly static screen. Its `run_ocr(image, det_threshold=None, rec_threshold=0.1, punct_conf_factor=1.0)` returns exactly what `MeikiOCR.run_ocr` would, but:

- an **identical frame** (same pixels and thresholds) returns the previous results without running any model;
- on a **changed frame**, detection runs again, and only boxes that are new or whose pixels changed are recognized. A box is reused only when its coordinates are identical to a previous box.

Measured on 30 synth-v2 screens (CPU): an identical frame takes ~2 ms instead of ~188 ms. A frame with one line changed saves little (~167 vs ~171 ms), because detection dominates and the remaining lines are recognized in one batch anyway.

The cache keeps a copy of the last frame and isn't thread-safe; use one per video stream. `stats` counts `frames`, `unchanged_frames`, `reused_lines` and `recognized_lines`, and `clear()` resets it.

## `group_blocks(results)`

A module-level function (`from meikiocr import group_blocks`) that groups `run_ocr` lines into text blocks, such as the wrapped rows of one dialogue box or a block of vertical columns. It's additive: the per-line output is unchanged, and `results` isn't modified.

```python
results = ocr.run_ocr(image)
for block in group_blocks(results):
    print(block["text"])                 # the block's lines joined without a separator
```

**Returns:** a list of `{"lines": [indices into results], "is_vertical": bool, "bbox": [x1, y1, x2, y2], "text": str}`, ordered by each block's first line. Lines without characters are skipped. Two lines of the same orientation and similar thickness (row height or column width within 1.5x) join when they're neighbouring lines of a paragraph (overlapping along the reading direction, less than 1.5 thicknesses apart across it) or pieces of one line (overlapping across it, less than 2 thicknesses apart along it). Rows and columns never share a block.

On the synth-v2 benchmark, where every image holds one block, 282 of the 296 images with more than one line come out as one block. That set can't show over-grouping (two separate boxes stacked close together would merge), so check it on your own screens.

## `run_detection(image, conf_threshold=0.5, region=None)`

`region` works as in `run_ocr`.

Runs only the detection model. Faster than `run_ocr` when you only need line positions.

**Returns:** a list of `{"bbox": [x1, y1, x2, y2], "conf": float}` dicts in reading order (the same order as `run_ocr`), where `conf` is the detector's score for the line box.

> The top-level README shows `run_detection(self, image, det_threshold=..., rec_threshold=...)`. That is not the real signature: the only threshold argument is `conf_threshold`, and `self` should not be passed.

## `run_recognition(text_line_images, conf_threshold=0.1, punct_conf_factor=1.0)`

Runs only recognition, on images that are already cropped to a single text line each.

| Parameter | Meaning |
| --- | --- |
| `text_line_images` | List of BGR arrays, one text line each |
| `conf_threshold` | Same as `rec_threshold` in `run_ocr` |
| `punct_conf_factor` | Same as in `run_ocr` |

**Returns:** a list with one line dict per input image, in input order. Character boxes are in each crop's own coordinate space. Orientation is decided per image (`height > width` means vertical).

Differences from `run_ocr`:

- Each image is run through the model in its own inference call; there is no batching across images and `max_batch_size` isn't used.
- Tall vertical crops are still split into overlapping segments, but all segments of one image go through the model in a single call.

## Logging

The module logs to `logging.getLogger("meikiocr.ocr")`, which has a `NullHandler` attached, so nothing is printed unless you configure logging:

```python
import logging
logging.basicConfig(level=logging.INFO)    # shows the chosen provider and batch size
logging.basicConfig(level=logging.DEBUG)   # very verbose: box counts, vertical split segments, every kept or suppressed character
```

A `WARNING` is logged whenever a model is not in the local cache and has to be downloaded.

## Thread safety

ONNX Runtime sessions are safe to call from several threads, and `MeikiOCR` keeps no per-call state on the instance, so one instance can be shared between threads. Thread spinning is disabled in the session options (see [architecture.md](architecture.md#onnx-runtime-session-options)).
