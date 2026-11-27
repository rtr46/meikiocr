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
- Predicts at most **48** characters per input (the vertical model: **24**). The pipeline cuts longer horizontal lines into overlapping pieces of at most 40 line-heights, and vertical lines by height, so a line can be longer than this.

**Trained replacements (optional, `det_model=` / `rec_model=` / `vrec_model=`)**

- The fork's **segmentation detector** (`training/det/`, 0.98 M parameters) has a different contract. It takes `images` only (`float32[N, 3, H, W]`, BGR in [0, 1], H and W multiples of 32) and returns `prob` (`float32[N, 1, H/2, W/2]`, a text-kernel map). meikiocr recognizes it by that single 4-D output (see [architecture.md](architecture.md#segmentation-detector)). It has no box limit.
- The **recognizer students** (`training/rec/`, 1.84 M parameters) keep the recognizers' contract exactly, including the vocabulary. A vertical student also carries the ONNX metadata `meikiocr.vrec_seg_crop = "0,0"`.

## Architecture

Inspected from the ONNX graphs (`onnx.load`; node and weight names survived export). All three are **D-FINE**-style detection transformers (the RT-DETR family): node names split into `model/backbone`, `model/encoder`, `model/decoder` and a `postprocessor`, and the decoder layers have deformable cross-attention (`cross_attn.sampling_offsets`, `attention_weights`, `GridSample`) plus the `gateway.gate` module that D-FINE adds over RT-DETR. The recognizers are the same detector design with one class per character: each "detection" is a character box, and its class is the Unicode code point.

| Model | File size | Parameters | Opset | Nodes | Queries (max outputs) |
| --- | --- | --- | --- | --- | --- |
| Detector | 14.5 MB | 3.55 M | 16 | 950 | 64 |
| Horizontal recognizer | 18.6 MB | 4.57 M | 16 | 1016 | 48 |
| Vertical recognizer | 12.9 MB | 3.15 M | 16 | 865 | 24 |

The batch dimension is dynamic (`N`) in all three. Output names differ: the detector returns `labels`, `boxes`, `scores`; the recognizers return `char_codes`, `boxes`, `scores` (the pipeline reads outputs by position, so this doesn't matter).

## Download and caching

- Models are fetched with `huggingface_hub.hf_hub_download` and stored in the standard Hugging Face cache. Its location follows the usual Hugging Face settings (`HF_HOME`, `HF_HUB_CACHE`, default `~/.cache/huggingface/hub`).
- Each model is looked up in the cache first (`local_files_only=True`), so a fully cached setup works offline and makes no network requests. If a model isn't cached, a warning is logged and it is downloaded.
- Hugging Face environment variables such as `HF_HUB_OFFLINE=1` and `HF_ENDPOINT` apply as usual.
- To use local model files, pass `det_model=` / `rec_model=` / `vrec_model=` to `MeikiOCR` (see [python-api.md](python-api.md)). To change the downloaded ones, change the `*_MODEL_REPO` and `*_MODEL_NAME` constants. If the input size changes, update the matching `INPUT_*` constants too.

## Practical limits

| Limit | Source | Practical effect |
| --- | --- | --- |
| 64 lines per image | Detection model | Text-heavy screens (for example a full menu or a web page) lose lines. Reading a `region` at a time works around this, and so does a segmentation detector (`det_model=`), which has no limit. |
| ~48 characters per recognizer input | Recognition model | Handled by splitting long lines into pieces. |
| Horizontal piece wider than 30:1 | Preprocessing | A piece of up to 40 line-heights is scaled to fit within 960 pixels, so its height drops to about 24 and small text loses some detail. |
| Vertical text | Model quality | Supported, but less accurate than horizontal. The upstream model often drops a column's first character. The vertical student (`vrec_model=`, see [training.md](training.md)) closes most of the gap. |
