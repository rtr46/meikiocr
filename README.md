# meikiocr

[![license: apache 2.0](https://img.shields.io/badge/license-apache%202.0-blue.svg)](LICENSE)
[![hugging face space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-space-blue)](https://huggingface.co/spaces/rtr46/meikiocr)
[![detection model](https://img.shields.io/badge/hugging%20face-detection%20model-yellow)](https://huggingface.co/rtr46/meiki.text.detect.v0)
[![recognition model](https://img.shields.io/badge/hugging%20face-recognition%20model-yellow)](https://huggingface.co/rtr46/meiki.txt.recognition.v0)

high-speed, high-accuracy, local ocr for japanese video games.

`meikiocr` is a python-based ocr pipeline that combines state-of-the-art detection and recognition models to provide an unparalleled open-source solution for extracting japanese text from video games and similar rendered content.

| original image | ocr result |
| :---: | :---: |
| ![input](https://github.com/user-attachments/assets/646fb178-113c-4ad9-837a-d8b19e77261b) | ![input_ocrresult](https://github.com/user-attachments/assets/00d27896-5ebd-41fb-989a-7d259534fc92) |


```
ナルホド
こ、こんなにドキドキするの、
小学校の学級裁判のとき以来です。
```

---

## this fork

This is a fork of [rtr46/meikiocr](https://github.com/rtr46/meikiocr), used as the lab for Hotaru Reader's text reader. It adds a benchmark ([docs/benchmark.md](docs/benchmark.md)), synthetic data tools, pipeline fixes, support for a trained segmentation detector, and the code that trained smaller models ([docs/training.md](docs/training.md)). The code stays under Apache 2.0, like upstream.

The trained models and their training data (fonts, text corpora, game footage, screenshots) aren't in this repository. The models ship with Hotaru under LGPL-3.0, like rtr46's. By default, meikiocr still downloads and runs rtr46's models. To use other models, pass `det_model=`, `rec_model=` and `vrec_model=` (in the CLI: `--det-model`, `--rec-model`, `--vrec-model`).

### trust me bro benchmarks

These compare rtr46's models with the new ones, which were partly taught by rtr46's. Everything was measured on one PC (Ryzen 5 1600, GTX 1070) in one session.

| | rtr46's models | new models |
| --- | --- | --- |
| size | 46.0 MB, 11.3 M parameters | **19.1 MB, 4.7 M parameters** |
| detector | D-FINE, 960x544, at most 64 lines | segmentation, up to 1600 px on the long side, no line limit |

The test set is 20 hand-labelled real screenshots: 15 game screens and 5 desktop or web pages. They aren't in this repository (four are shown below), and nothing was trained on them. Lower is better. Page CER is the share of characters read wrong over the whole screen. The small-text columns are line CER on text under 16 px.

| | games: page CER | desktop: page CER | games: small text | desktop: small text |
| --- | --- | --- | --- | --- |
| meikiocr, rtr46's models | 0.180 | 0.290 | 0.274 | 0.484 |
| meikiocr, new models | **0.167** | **0.179** | **0.113** | **0.354** |
| Hotaru, rtr46's models | **0.141** | 0.281 | 0.118 | 0.482 |
| Hotaru, new models | 0.180 | **0.179** | **0.108** | **0.337** |

Speed is the median time to read one screen, pooled over three timed passes after a warm-up pass. Hotaru runs the CPU with 4 threads, so a game keeps its cores; meikiocr uses all of them.

| median ms per screen | games: rtr46's | games: new | desktop: rtr46's | desktop: new |
| --- | --- | --- | --- | --- |
| meikiocr, CPU | 197 | **179** | 738 | **604** |
| Hotaru, CPU | 259 | **208** | 804 | **537** |
| Hotaru, GPU (WebGPU) | 128 | **89** | 357 | **159** |

In these screenshots, each box is coloured by how its line was read: green exactly, yellow with a few characters wrong (up to a third), red worse, or a box on no text line. Magenta outlines a text line that no box found. These are meikiocr on the CPU, and you can click an image for full size.

![a table of grammar points on a web page: page CER 0.23 with rtr46's models, 0.07 with the new ones](docs/images/benchmark/desktop-table.jpg)

![VS Code with a Japanese terminal session: page CER 0.24 against 0.11](docs/images/benchmark/desktop-editor.jpg)

The intro of Japanese Wikipedia's 日本語 article, close up from a 2560x1440 screen. The page has no hand labels, so the boxes are cyan. The header counts what each side read on the whole page: rtr46's detector stops at its 64-line limit, while the new one finds 147 lines. Under each side are the lines it read in this part.

![the article's intro close up: rtr46's models skip whole sentences, the new ones read them](docs/images/benchmark/wikipedia-intro.jpg)

![a game's build menu with small text: page CER 0.27 against 0.17](docs/images/benchmark/game-menu.jpg)

![a dithered PC-98 game screen: page CER 0.22 against 0.09](docs/images/benchmark/game-pc98.jpg)

![a crafting menu in Skyrim: page CER 0.16 against 0.12](docs/images/benchmark/game-crafting-menu.jpg)

Close to a tie: on this RPG dialogue box, both read nearly everything (page CER 0.02 with rtr46's models, 0.04 with the new ones).

![an RPG dialogue box: page CER 0.02 against 0.04](docs/images/benchmark/game-rpg-dialogue.jpg)

Where the new models lose: on this title screen they box the cartoon cats and break both buttons into pieces.

![a cartoon game title screen: page CER 0.51 with rtr46's models, 0.97 with the new ones](docs/images/benchmark/game-title.jpg)

The fine print:

- 20 screenshots is a small sample, and Claude labelled them, not a native reader.
- In Hotaru, rtr46's models still read games better (0.141 against 0.180). Hotaru's handling of rtr46's detector reads games better than meikiocr's does, and why hasn't been found yet. The new detector also still merges a row of game buttons (AUTO / SKIP / LOG) into one box and misses stylized logos.
- **Steins;Gate**, a game that was never in the training data, shows a gap the labelled screens miss. The new recognizers misread its dialogue font (に as I, と as ど). Over 150 frames with no hand labels, their text differs from rtr46's near-perfect reads in 30% of characters.
- On the GPU, Hotaru's peak graphics memory was higher with the new models: 1.9 GB against 1.3 GB with rtr46's (vertical text on, after reading all 20 screenshots). Both halves add to it, the recognizers the most.
- On synth-v2, the standard synthetic set, meikiocr's page CER goes from 0.156 to 0.006 and its vertical CER from 0.364 to 0.009. The new models were trained on screens from the same generator, so that set only shows nothing broke. It's also the only set here with vertical text.

All the tables, including each model swapped in on its own, are in [docs/benchmark.md](docs/benchmark.md#upstream-against-the-new-models).

---

## live demo

the easiest way to see `meikiocr` in action is to try the live demo hosted on hugging face spaces. no installation required!

**[try the meikiocr live demo here](https://huggingface.co/spaces/rtr46/meikiocr)**

---

## core features

*   **high accuracy:** purpose-built and trained on japanese video game text, `meikiocr` significantly outperforms general-purpose ocr tools like paddleocr or easyocr on this specific domain.
*   **high speed:** the architecture is pareto-optimal, delivering exceptional performance on both cpu and gpu.
*   **fully local & private:** unlike cloud-based services, `meikiocr` runs entirely on your machine, ensuring privacy and eliminating api costs or rate limits.
*   **cross-platform:** it works wherever onnx runtime runs, providing a much-needed local ocr solution for linux users.
*   **open & free:** both the code and the underlying models are freely available under permissive licenses.

## performance & benchmarks

`meikiocr` is built from two highly efficient models that establish a new pareto front for japanese text recognition. this means they offer a better accuracy/latency tradeoff than any other known open-weight model.

| detection (cpu) | detection (gpu) |
|:---:|:---:|
| ![accuracy_vs_cpu_latency](https://cdn-uploads.huggingface.co/production/uploads/68f7a26cfcf6939fd30fb19f/91aWIOgNQ9N8G7iaspRKX.png) | ![accuracy_vs_gpu_latency](https://cdn-uploads.huggingface.co/production/uploads/68f7a26cfcf6939fd30fb19f/61-T8E9RNnGtaHDCWcU23.png) |

| recognition (cpu) | recognition (gpu) |
| :---: | :---: |
| ![accuracy_vs_cpu_latency](https://cdn-uploads.huggingface.co/production/uploads/68f7a26cfcf6939fd30fb19f/NoTZVOLPhHMFW-O3fmgif.png) | ![accuracy_vs_gpu_latency](https://cdn-uploads.huggingface.co/production/uploads/68f7a26cfcf6939fd30fb19f/UQdnt0dN4qSpvBKLrkRZE.png) |

## installation

```bash
pip install meikiocr
```

### for nvidia gpu users (recommended)

for a massive performance boost, you can install the gpu-enabled version of the onnx runtime. this will be detected automatically by the script.

```bash
pip install meikiocr
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

## usage - cli

after installation, you can use the `meikiocr` tool directly from your terminal.

```bash
meikiocr image.png
```

### options

*   **save visualization:** draw bounding boxes and save the result to a file.
    ```bash
    meikiocr image.png --output result.jpg
    ```
*   **json output:** get detailed results (coordinates, confidence scores) for integration with other scripts.
    ```bash
    meikiocr image.png --json
    ```
*   **adjust thresholds:** fine-tune detection and recognition sensitivity.
    ```bash
    meikiocr image.png --det-threshold 0.6 --rec-threshold 0.2
    ```

run `meikiocr --help` for a full list of available options.


## usage - python

this is how meikiocr can be called. you can also run [demo.py](https://github.com/rtr46/meikiocr/blob/main/demo.py) for additional visual output.

```python
import cv2
import numpy as np
from urllib.request import urlopen
from meikiocr import MeikiOCR

IMAGE_URL = "https://huggingface.co/spaces/rtr46/meikiocr/resolve/main/example.jpg"

with urlopen(IMAGE_URL) as resp:
    image = cv2.imdecode(np.asarray(bytearray(resp.read()), dtype="uint8"), cv2.IMREAD_COLOR)

ocr = MeikiOCR() # Initialize the OCR pipeline
results = ocr.run_ocr(image) # Run the full OCR pipeline
print('\n'.join([line['text'] for line in results if line['text']]))

```

### adjusting thresholds

you can adjust the confidence thresholds for both the text line detection and the character recognition models. lowering the thresholds results in more detected text lines and characters, while higher values prevent false positives.

```python
MeikiOCR().run_ocr(image, det_threshold=0.8, rec_threshold=0.2) # less, but more confident text boxes and characters returned
```

### running dedicated detection

if you only care about the position of the text and not the content you can run the detection by itself, which is faster than running the whole ocr pipeline:
```python
MeikiOCR().run_detection(image, conf_threshold=0.8) # only returns text line boxes and their confidence
```
in the same way you can also run_recognition by itself on images of precropped text lines.

## how it works

`meikiocr` is a two-stage pipeline:
1.  **text detection:** the [meiki.text.detect.v0](https://huggingface.co/rtr46/meiki.text.detect.v0) model first identifies the bounding boxes of all text lines in the image.
2.  **text recognition:** each detected text line is then cropped and processed in a batch by the [meiki.text.recognition.v0](https://huggingface.co/rtr46/meiki.txt.recognition.v0) model, which recognizes the individual characters within it.

## limitations

while `meikiocr` is state-of-the-art for its niche, it's important to understand its design constraints:
*   **domain specific:** it is highly optimized for rendered text from video games and may not perform well on handwritten or complex real-world scene text.
*   **architectural limits:** the detection model is capped at finding 64 text boxes, and the recognition model can process up to 48 characters per line. these limits are sufficient for over 99% of video game scenarios but may be a constraint for other use cases.
*   **vertical text line accuracy:** vertical text line support is in beta. it should work, but dont expect the same level of accuracy as on horizontal lines.

## advanced usage & potential

the `meiki_ocr.py` script provides a straightforward implementation of a post-processing pipeline that selects the most confident prediction for each character. however, the raw output from the recognition model is richer and can be used for more advanced applications. for example, one could build a language-aware post-processing step using n-grams to correct ocr mistakes by considering alternative character predictions.

this opens the door for `meikiocr` to be integrated into a variety of projects.

## license

this project is licensed under the apache 2.0 license. see the [license](LICENSE) file for details.
