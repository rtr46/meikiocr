# Getting started

## Requirements

- Python 3.8 or newer
- Dependencies (installed automatically): `numpy`, `opencv-python-headless`, `huggingface-hub`, `onnxruntime`
- Internet access on the first run only, to download the models (see [models.md](models.md))

## Install

From PyPI:

```bash
pip install meikiocr
```

From a checkout of this repo (editable, for development):

```bash
pip install -e .
```

Both register the `meikiocr` console command.

## NVIDIA GPU

Replace the CPU runtime with the GPU build of ONNX Runtime:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

No code change is needed. `MeikiOCR` picks `CUDAExecutionProvider` automatically when it is available. Having both `onnxruntime` and `onnxruntime-gpu` installed at once can cause conflicts, which is why the CPU package is uninstalled first.

To confirm which provider is in use, check `ocr.active_provider` after creating `MeikiOCR()`, or enable `INFO` logging (see [python-api.md](python-api.md#logging)).

## First run

```bash
meikiocr screenshot.png
```

The first call downloads three model files from Hugging Face into the standard Hugging Face cache (usually `~/.cache/huggingface/hub`). Later runs load from the cache without network access.

Or from Python:

```python
import cv2
from meikiocr import MeikiOCR

image = cv2.imread("screenshot.png", cv2.IMREAD_COLOR)  # BGR, HxWx3
ocr = MeikiOCR()
for line in ocr.run_ocr(image):
    if line["text"]:
        print(line["text"])
```

`demo.py` in the repo root does the same thing with a sample image fetched from the Hugging Face Space, and also writes `demo_result.jpg` with a green box around each recognized character:

```bash
python demo.py
```

## What it is good at, and what it isn't

- Built for **rendered** text: game dialogue boxes, menus, UI. Handwriting and photographed real-world scene text are out of scope and will perform poorly.
- At most **64 text lines** per image and about **48 characters per line** (model limits).
- **Vertical text** is supported but is less accurate than horizontal text.
