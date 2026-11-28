# meikiocr (fork)

[![license: apache 2.0](https://img.shields.io/badge/code-apache%202.0-blue.svg)](LICENSE)
[![models: lgpl 3.0](https://img.shields.io/badge/models-lgpl%203.0-blue.svg)](https://www.gnu.org/licenses/lgpl-3.0.html)
[![upstream](https://img.shields.io/badge/upstream-rtr46%2Fmeikiocr-yellow)](https://github.com/rtr46/meikiocr)

A fork of [rtr46/meikiocr](https://github.com/rtr46/meikiocr), the local OCR for Japanese video games. This fork is the lab
behind Hotaru Reader's text reader: it trains smaller models with rtr46's models
as teachers, and measures them against rtr46's on real screenshots. These are the "trust me bro benchmarks".

The models are 19 MB against rtr46's 46 MB. They read desktop pages and small text much better than rtr46's models,
and games about as well.

---

## Latest models

| | file | size | parameters | what it is |
| --- | --- | --- | --- | --- |
| detector | `detect.onnx` | 3.9 MB | 0.97 M | segmentation detector, any screen size, no line limit (`det-auth-tbj-ft`) |
| horizontal reader | `recognize.onnx` | 7.7 MB | 1.84 M | `hrec-r4` |
| vertical reader | `recognize-vertical.onnx` | 7.6 MB | 1.84 M | `vrec-ft` |

They're in the [releases](https://github.com/seanmcbroom/meikiocr/releases), each with its training checkpoint (`checkpoints/*.pt`, to fine-tune from) and a `MODELS.md` with SHA-256 sums. Hotaru ships them as its "Desktop pages" models. To use them in meikiocr:

```python
from meikiocr import MeikiOCR

ocr = MeikiOCR(det_model="models/detect.onnx", rec_model="models/recognize.onnx",
               vrec_model="models/recognize-vertical.onnx")
```

```bash
meikiocr image.png --det-model models/detect.onnx --rec-model models/recognize.onnx \
    --vrec-model models/recognize-vertical.onnx
```

Without those arguments meikiocr downloads and runs rtr46's models, as upstream does.

---

## Trust me bro benchmarks

rtr46's models against the latest ones, on one PC (Ryzen 5 1600, GTX 1070) in one session. "meikiocr" is this
repository's Python pipeline; "Hotaru" is Hotaru Reader's own TypeScript port of it, with rtr46's models as its "Games"
set and the new ones as its "Desktop pages" set.

### Accuracy

The sets are hand-labelled real screenshots that nothing was trained on. They aren't in this repository; some are shown below.

| set | what |
| --- | --- |
| game screenshots | 15 screens from different games |
| desktop pages | 5 web and app pages |
| held-out games | 55 frames from three let's-plays: Final Fantasy Resonance, The Legend of Zelda: Ocarina of Time (remake), Steins;Gate ELITE |
| Taiko | 20 frames of Taiko no Tatsujin: stylized vertical song titles, lyrics, quiz screens |

Page CER is the share of characters read wrong over the whole screen. Lower is better.

| page CER | game screenshots | desktop pages | held-out games | Taiko |
| --- | --- | --- | --- | --- |
| meikiocr, rtr46's models | 0.180 | 0.290 | **0.131** | 0.763 |
| meikiocr, new models | **0.164** | **0.179** | 0.185 | **0.624** |
| Hotaru, rtr46's models | **0.141** | 0.281 | **0.133** | 0.810 |
| Hotaru, new models | 0.177 | **0.182** | 0.185 | **0.730** |

Small text (lines under 16 px), line CER in meikiocr: game screenshots 0.274 with rtr46's models against **0.113** with the
new ones, desktop pages 0.484 against **0.322**.

The readers alone, on the dialogue lines of the held-out games (the labelled boxes, so no detector is involved), characters read right:

| | Final Fantasy | Zelda | Steins;Gate |
| --- | --- | --- | --- |
| rtr46's reader | 98.3% | 100% | **95.8%** |
| new reader | **99.6%** | 100% | 94.3% |

### Speed and size

Speed is the median time to read one screen, pooled over three timed passes after a warm-up pass, on the game screenshots
and desktop pages. Hotaru runs the CPU with 4 threads, so a game keeps its cores; meikiocr uses all of them.

| median ms per screen | games: rtr46's | games: new | desktop: rtr46's | desktop: new |
| --- | --- | --- | --- | --- |
| meikiocr, CPU | 212 | **152** | 665 | **477** |
| Hotaru, CPU | 265 | **250** | 752 | **580** |
| Hotaru, GPU (WebGPU) | 124 | **74** | 338 | **158** |

| | rtr46's models | new models |
| --- | --- | --- |
| size | 46.0 MB, 11.3 M parameters | **19.1 MB, 4.7 M parameters** |
| detector | D-FINE, 960x544, at most 64 lines | segmentation, up to 1600 px on the long side, no line limit |

### Screenshots

meikiocr on the CPU, rtr46's models on the left. Each box is coloured by how its line was read: green exactly, yellow with
a few characters wrong (up to a third), red worse, or a box on no text line. Magenta outlines a text line no box found,
and grey a region the labels don't judge. Under each side are the lines it read. Click an image for full size.

A table of grammar points on a web page (page CER 0.23 against 0.05):

![a grammar table on a web page](docs/images/benchmark/desktop-table.jpg)

The intro of Japanese Wikipedia's 日本語 article, close up from a 2560x1440 screen. It has no hand labels, so the boxes are cyan,
and the header counts what each side read on the whole page. rtr46's detector stops at its 64-line limit; the new one
finds 145 lines:

![the article's intro: rtr46's models skip whole sentences, the new ones read them](docs/images/benchmark/wikipedia-intro.jpg)

A game's build menu with small text (0.27 against 0.09):

![a build menu with small text](docs/images/benchmark/game-menu.jpg)

A dithered PC-98 screen (0.22 against 0.09):

![a dithered PC-98 game screen](docs/images/benchmark/game-pc98.jpg)

Skyrim's crafting menu (0.16 against 0.15):

![a crafting menu in Skyrim](docs/images/benchmark/game-crafting-menu.jpg)

An RPG dialogue box, where both read nearly everything (0.02 against 0.04):

![an RPG dialogue box](docs/images/benchmark/game-rpg-dialogue.jpg)

Steins;Gate's dialogue font draws its strokes with gaps (た in two pieces). The reader before the latest one got 79% of
those characters right; this one reads the line perfectly, like rtr46's (both 0.00):

![a Steins;Gate dialogue line, read perfectly by both](docs/images/benchmark/steinsgate-dialogue.jpg)

Zelda dialogue with furigana: rtr46's detector boxes the furigana as lines of their own, the new one leaves them out
(0.53 against 0.00):

![Zelda dialogue with furigana](docs/images/benchmark/zelda-furigana.jpg)

A Taiko no Tatsujin quiz screen, with the big 第7問 banner only the new detector finds (0.73 against 0.21):

![a Taiko quiz screen](docs/images/benchmark/taiko-quiz.jpg)

And a loss: in Zelda's HUD the new detector boxes the row of hearts, which reads as junk (0.75 against 3.00; a page's
CER can pass 1 when the junk is longer than its text):

![Zelda's HUD: the new detector boxes the hearts](docs/images/benchmark/zelda-hud.jpg)

### The fine print

- The sets are small (95 screens and frames in all), and Claude labelled them, not a native reader.
- **rtr46's models still read games better** (held-out games 0.131 against 0.185), mostly on clean dialogue and button
  labels; the new ones win on desktop pages, small text and stylized text.
- **Steins;Gate isn't unseen for the new reader.** It learned that font from other frames of the same let's-play (never
  the test frames, and no line of them); Final Fantasy, Zelda and Taiko are unseen. Before that it got 79% of Steins;Gate's
  dialogue right: an unusual font the reader hasn't seen can still trip it up.
- The new detector still boxes some HUD icons (Zelda's hearts, Taiko's music waveform) and joins a row of game buttons
  (AUTO / SKIP / LOG) into one box. The new reader misreads Steins;Gate's stylized "AUTO" button.
- In Hotaru, Taiko's stylized song lists read worse with the new detector than with the one before it (0.689 -> 0.730),
  though still better than with rtr46's models.

Every table, each model swapped in on its own, and the earlier rounds are in [docs/benchmark.md](docs/benchmark.md).

---

## What was trained

- **A segmentation detector** that replaces D-FINE's 960x544, 64-line one. It's trained on synthetic screens, then on real
  game footage where rtr46's models act as the judge: they say which boxes are icons, button glyphs, counters or furigana
  (not text) and which Japanese lines the detector missed.
- **Recognizers** (horizontal and vertical) with the upstream ONNX contract and vocabulary, at 1.84 M parameters each. They
  learned on synthetic lines in 34 fonts. The horizontal reader then fine-tuned briefly on real game lines.
- What didn't work is recorded too. More teachers for the same five training games changed nothing; a few minutes of
  footage from a game with an unusual font fixed that font.

How: [docs/training.md](docs/training.md). Measurements: [docs/benchmark.md](docs/benchmark.md). Plans:
[docs/roadmap.md](docs/roadmap.md).

---

## Using meikiocr

Everything here works with rtr46's models (the default) and with the models above.

```bash
pip install git+https://github.com/seanmcbroom/meikiocr   # this fork (pip install meikiocr is rtr46's release)
```

For an NVIDIA GPU, swap the ONNX runtime; meikiocr uses CUDA when it's there:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

From the command line:

```bash
meikiocr image.png                    # plain text
meikiocr image.png --json             # every character with its box and confidence
meikiocr image.png --output result.jpg  # draw the boxes
meikiocr image.png --det-threshold 0.6 --rec-threshold 0.2
```

From Python:

```python
import cv2
from meikiocr import MeikiOCR

image = cv2.imread("screenshot.png")
ocr = MeikiOCR()
for line in ocr.run_ocr(image):           # lines in reading order
    print(line["text"])                   # also line["chars"] (each with "char", "bbox", "conf") and line["is_vertical"]

ocr.run_detection(image, conf_threshold=0.8)   # only the line boxes, faster
```

More in [docs/getting-started.md](docs/getting-started.md), [docs/cli.md](docs/cli.md),
[docs/python-api.md](docs/python-api.md) and [docs/output-format.md](docs/output-format.md).

---

## Credits and licence

- [rtr46/meikiocr](https://github.com/rtr46/meikiocr): the original pipeline and models
  ([detection](https://huggingface.co/rtr46/meiki.text.detect.v0), [recognition](https://huggingface.co/rtr46/meiki.txt.recognition.v0),
  [live demo](https://huggingface.co/spaces/rtr46/meikiocr)). The new models learned from them.
- The synthetic training text was drawn in Windows' own Japanese fonts and free fonts, most of them from Google Fonts
  (SIL Open Font License). No font and no training data (corpora, footage, screenshots) is in this repository or the
  releases.

The code is under the Apache 2.0 licence, like upstream ([LICENSE](LICENSE)). The models are under LGPL-3.0, like rtr46's.
