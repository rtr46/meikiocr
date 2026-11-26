# Models

`meikiocr` uses three ONNX models, published on Hugging Face. The names are configured as constants at the top of `meikiocr/ocr.py`.

| Role | Repo | File | Input size (W x H) |
| --- | --- | --- | --- |
| Text-line detection | [`rtr46/meiki.text.detect.v0`](https://huggingface.co/rtr46/meiki.text.detect.v0) | `meiki.text.detect.v0.1.960x544.onnx` | 960 x 544 |
| Horizontal recognition | [`rtr46/meiki.txt.recognition.v0`](https://huggingface.co/rtr46/meiki.txt.recognition.v0) | `meiki.text.rec.v0.960x32.onnx` | 960 x 32 |
| Vertical recognition | [`rtr46/meiki.txt.recognition.v0`](https://huggingface.co/rtr46/meiki.txt.recognition.v0) | `meiki.text.rec.v0.vertical.32x480.onnx` | 32 x 480 |

Note the different spellings of the two repos: `text.detect` but `txt.recognition`.

## Inputs and outputs

Both model families produce the same kind of output: a set of `(labels, boxes, scores)` per image.

**Detection**

- Inputs, in order: the image tensor `float32[1, 3, 544, 960]` (BGR, values in [0, 1]) and a target size `int64[1, 2]` given as `[width, height]`. Boxes are scaled to that target size.
- Outputs: `labels`, `boxes` (`[x1, y1, x2, y2]`), `scores`. Inputs are passed by position (`get_inputs()[0]` and `[1]`), not by name.
- Returns at most **64** boxes.

**Recognition (both orientations)**

- Inputs by name: `images` (`float32[N, 3, H, W]`) and `orig_target_sizes` (`int64[1, 2]`, always the model's own `[W, H]`).
- Outputs: `labels` (Unicode code points; decoded with `chr`), `boxes` (per-character boxes in tensor pixels), `scores`.
- Predicts at most **48** characters per input. The pipeline cuts longer horizontal lines into overlapping pieces of at most 40 line-heights, and vertical lines by height, so a line can be longer than this.

## Download and caching

- Models are fetched with `huggingface_hub.hf_hub_download` and stored in the standard Hugging Face cache. Its location follows the usual Hugging Face settings (`HF_HOME`, `HF_HUB_CACHE`, default `~/.cache/huggingface/hub`).
- Each model is looked up in the cache first (`local_files_only=True`), so a fully cached setup works offline and makes no network requests. If a model isn't cached, a warning is logged and it is downloaded.
- Hugging Face environment variables such as `HF_HUB_OFFLINE=1` and `HF_ENDPOINT` apply as usual.
- To use different model files (for example a new model version), change the `*_MODEL_REPO` and `*_MODEL_NAME` constants. If the input size changes, update the matching `INPUT_*` constants too.

## Practical limits

| Limit | Source | Practical effect |
| --- | --- | --- |
| 64 lines per image | Detection model | Text-heavy screens (for example a full menu) can lose lines. Splitting the image into tiles and OCRing each tile works around this. |
| ~48 characters per recognizer input | Recognition model | Handled by splitting long lines into pieces. |
| Horizontal piece wider than 30:1 | Preprocessing | A piece of up to 40 line-heights is scaled to fit within 960 pixels, so its height drops to about 24 and small text loses some detail. |
| Vertical text | Model quality | Supported, but less accurate than horizontal. |
