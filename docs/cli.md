# CLI reference

Installed as the `meikiocr` console script (entry point `meikiocr.cli:main`). It can also be run as `python -m meikiocr.cli`.

```
meikiocr IMAGE_PATH [--output PATH] [--json]
                    [--det-threshold F] [--rec-threshold F] [--punct-factor F]
                    [--provider NAME] [--det-model FILE] [--rec-model FILE] [--vrec-model FILE] [--version]
```

## Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `image_path` | (required) | Image file to OCR. Anything `cv2.imread` can decode (PNG, JPEG, BMP, WebP, ...). |
| `--output`, `-o` | none | Write a copy of the image with a green 1px rectangle around every recognized character. |
| `--json` | off | Print the full result list as JSON instead of plain text. |
| `--det-threshold` | the detector's | Minimum confidence for a detected text line to be kept: 0.5 for the default detector, 0.7 for a segmentation detector (`--det-model`). |
| `--rec-threshold` | `0.1` | Minimum confidence for a recognized character to be considered. |
| `--punct-factor` | `1.0` | Multiplier applied to punctuation confidence before overlap resolution. Values below 1.0 let overlapping non-punctuation characters win. `demo.py` uses `0.2`. |
| `--det-model`, `--rec-model`, `--vrec-model` | downloaded models | Local ONNX files to use instead of the downloaded detector, horizontal recognizer or vertical recognizer, for example the models trained in `training/` (see [python-api.md](python-api.md)). A missing file is an error. |
| `--provider` | auto | ONNX Runtime execution provider, e.g. `CUDAExecutionProvider` or `CPUExecutionProvider`. If the named provider isn't available, a warning is logged and it falls back to automatic selection. |
| `--region X1,Y1,X2,Y2` | whole image | Read only this part of the image (see `region` in [python-api.md](python-api.md)). Boxes stay in full-image coordinates. |
| `--point X,Y` | none | Print only the line under this point, then the index and character under it (tab-separated). With `--json`, prints the `ocr_at_point` result. Exits with status 2 if no line is there. |
| `--window WxH` | whole image | With `--point`: read only a window of this size around the point. |
| `--version` | | Print the package version and exit. |

See [architecture.md](architecture.md) for exactly where each threshold is applied.

## Output

**Plain text (default):** one recognized line per output line, in reading order: rows top to bottom, and a block of vertical columns right to left (see [output-format.md](output-format.md)). Lines with empty text are omitted.

**JSON (`--json`):** the full list returned by `MeikiOCR.run_ocr`, pretty-printed with `ensure_ascii=False` so Japanese is readable. Unlike plain-text mode, lines with empty text are **included**, so array indices line up with detection boxes. The schema is in [output-format.md](output-format.md).

When `--output` is given in plain-text mode, a final line `Saved visualization to PATH` is printed after a blank line. In `--json` mode this message is suppressed so stdout stays valid JSON for piping.

## Exit codes and errors

| Code | Cause |
| --- | --- |
| `0` | Success (including when no text was found; output is then empty, or `[]` with `--json`) |
| `1` | The input file doesn't exist, can't be decoded as an image, or `MeikiOCR` failed to initialize (for example the models couldn't be downloaded). The message goes to stderr. |
| `2` | Invalid arguments (argparse) |

Errors raised during OCR itself are not caught and produce a Python traceback.

## Examples

```bash
meikiocr shot.png
meikiocr shot.png --json > result.json
meikiocr shot.png -o boxes.jpg
meikiocr shot.png --det-threshold 0.6 --rec-threshold 0.2
meikiocr shot.png --punct-factor 0.2
meikiocr shot.png --provider CPUExecutionProvider
```
