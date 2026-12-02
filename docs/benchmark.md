# Benchmark

Every pipeline or model change should be measured, not eyeballed. The benchmark has three parts:

| Part | Path | Role |
| --- | --- | --- |
| Synthetic data generator | `tools/synth/generate.py` | Renders Japanese text with exact ground truth |
| Scorer | `bench/evaluate.py` (+ `bench/metrics.py`) | Runs `MeikiOCR` over a dataset and computes metrics |
| Reports | `bench/results/*.json` | Local summaries to compare against (git-ignored, except `baseline.json`) |

Dev dependencies: `pip install -e . -r requirements-dev.txt` (adds `pytest` and `pillow`).

## Quick start

```bash
# 1. generate the standard synthetic set (deterministic for a given seed + fonts)
python tools/synth/generate.py --out bench/data/synth --count 200 --seed 0

# 2. score the current code against the committed baseline
python bench/evaluate.py --data bench/data/synth --provider CPUExecutionProvider \
    --compare bench/results/baseline.json

# 3. save a new report when a change is accepted
python bench/evaluate.py --data bench/data/synth --provider CPUExecutionProvider \
    --out bench/results/<short-change-name>.json
```

`bench/data/` is git-ignored. Regenerate it with the command above. `bench/results/` is git-ignored too, except `baseline.json`. The other reports this page names were recorded locally, and their numbers are copied into the text and tables here. On Windows, prefix commands with `PYTHONIOENCODING=utf-8` (or set it globally) if Japanese text causes `UnicodeEncodeError` in the console.

## Synthetic data

`tools/synth/generate.py` draws 1-4 horizontal lines (dialog-box style) or 1-4 vertical columns (read right to left) on random backgrounds: solid, gradient, noise, or blocks. Effects include an optional text panel, outline stroke, drop shadow, blur, and a "pixel" mode that renders small and upscales with nearest-neighbor. Text comes from `tools/synth/corpus.txt`, one line per entry, so add lines there to widen coverage.

- Fonts default to installed Japanese system fonts (MS Gothic/Mincho, Meiryo, Yu Gothic and BIZ UD on Windows; Noto CJK on Linux; Hiragino on macOS). Pass `--font PATH` (repeatable) to choose explicitly. **The dataset depends on the fonts**, so a baseline is only comparable with data generated on the same machine/fonts.
- Character boxes are the rendered **ink** extent (plus the outline width), not the font's advance box.
- Vertical columns drop characters that need rotated vertical glyph forms (`ー「」…` and similar), because Pillow can't apply the OpenType `vert` feature without libraqm. `、` and `。` are placed in the top-right of their cell, as in real vertical text.
- Whitespace is rendered as spacing but never appears in the ground truth, because the recognizer doesn't output it.

Ground-truth JSON per image (`<stem>.json` next to `<stem>.png`):

```json
{"image": "000000.png", "width": 1280, "height": 720,
 "lines": [{"text": "...", "is_vertical": false, "bbox": [x1, y1, x2, y2],
            "chars": [{"char": "あ", "bbox": [x1, y1, x2, y2]}]}],
 "meta": {"font": "msgothic.ttc", "font_size": 32, ...}}
```

`lines` are in **reading order** (top-to-bottom for horizontal, right-to-left for vertical columns). The scorer only needs `lines[].text`, `lines[].bbox` and `lines[].is_vertical`, so hand-labeled real screenshots can use the same format.

## Metrics

| Metric | Meaning |
| --- | --- |
| `det_precision` / `det_recall` / `det_f1` | Detected line boxes vs ground-truth line boxes, greedily matched one-to-one at IoU ≥ 0.5 (`--iou`) |
| `line_cer` | Character error rate: edit distance summed over GT lines ÷ GT characters. An unmatched GT line counts as fully deleted, and an unmatched predicted line as fully inserted |
| `line_cer_horizontal` / `_vertical` | The same, split by the GT line's orientation (excludes false-positive characters) |
| `line_exact` | Fraction of GT lines recognized exactly |
| `page_cer` | CER of all lines joined in **output order** vs GT reading order. This is the only metric that penalizes wrong line order |
| `orientation_acc` | Fraction of matched lines whose `is_vertical` matches the GT |
| `latency_ms_*` | Wall time of one `run_ocr` call (after `--warmup` calls). Expect about ±10% noise between runs on the same machine |

Text is NFKC-normalized on both sides before comparison (the model outputs half-width `?` and `50` where games use `？` and `５０`). Use `--no-normalize` for raw scoring.

`--det-model`, `--rec-model` and `--vrec-model` score local ONNX files instead of the Hugging Face models (the report lists the model file names).

`--dump-predictions FILE` also writes the raw `run_ocr` output per image. Diffing two dumps is the strictest way to show that a refactor changed nothing.

## Baseline (upstream models, CPU)

`bench/results/baseline.json`: 200 images (`--seed 0`, Windows system fonts), `CPUExecutionProvider`:

The table is the upstream pipeline. `baseline.json` and `v2-python.json` were since re-recorded with duplicate-box suppression, right-to-left column order and 320-pixel vertical segments (det F1 0.984, line CER 0.071, vertical 0.127, page CER 0.063 here; synth-v2 line CER 0.191, page CER 0.163). Their latency (~150 ms p50 on both sets) is a noisier machine state, not a slowdown: compare latency only within one session.

| Metric | Value |
| --- | --- |
| det F1 | 0.981 |
| line CER (all / horizontal / vertical) | 0.110 / 0.032 / 0.223 |
| line exact | 0.591 |
| page CER | 0.244 |
| latency p50 / p95 | ~150 ms / ~190 ms |

What it shows: horizontal text is in good shape. Vertical text is about 7x worse. In tightly packed vertical blocks, the detector also emits horizontal boxes across the tops of the columns, and the first character of each column is often lost. Page CER is high partly because vertical columns are output in top-edge order instead of right-to-left.

## Scoring Firefly

This fork is the lab for [Firefly](../../hotaru), which runs its own TypeScript port of the pipeline (`src/server/ocr/meiki.ts`). `--hotaru URL` scores a running Firefly server through `POST /api/ocr` (PNG body) instead of this repo's package. Use a **scratch** server, because a running Firefly holds port 7272:

```bash
# scratch data dir with its own config.json
mkdir -p /tmp/hotaru-data
echo '{ "port": 7373, "ocrEngine": "meiki", "ocrDevice": "cpu", "openBrowser": false }' > /tmp/hotaru-data/config.json
(cd ../hotaru && node src/server/main.ts --no-browser --data /tmp/hotaru-data) &
# wait until GET /api/ocr/settings says "ready":true, then:
python bench/evaluate.py --data bench/data/synth --hotaru http://127.0.0.1:7373 \
    --compare bench/results/hotaru-baseline.json
```

- Firefly reports lines only through their characters. A line's box is the union of its character boxes, and lines with no characters are invisible. Detection P/R is therefore measured after recognition and isn't directly comparable with the Python path.
- `latency_ms_*` is Firefly's own `engineMs` (decode + detect + recognize, without HTTP).
- `--gray` converts images to gray first. That's what Desktop mode feeds the engine (capture-card reads send color).
- `ocrDevice: "gpu"` measures Firefly's WebGPU path. Its outputs should match the CPU's.

**Firefly baseline** (`bench/results/hotaru-baseline.json` / `-gray.json`, Firefly 0.5.13, CPU, same 200 images):

| Metric | Color | Gray | Python package |
| --- | --- | --- | --- |
| det F1 | 0.871 | 0.848 | 0.981 |
| line CER horizontal | 0.045 | 0.042 | 0.032 |
| line CER vertical | 1.48 | 1.43 | 0.223 |
| page CER | 0.683 | 0.694 | 0.244 |
| latency p50 | ~205 ms | ~200 ms | ~150 ms |

Firefly is horizontal-only, so it reads vertical columns as sideways garbage. A CER above 1 means it outputs more wrong characters than the line has. Gray input costs almost nothing. Firefly's horizontal CER is a little worse than the Python package's; candidate causes are stretch vs letterbox detection and the 0.4 vs 0.5 detection threshold.

**With vertical text** (Firefly branch `feat/meiki-vertical`, `ocrVertical: true`; `bench/results/hotaru-vertical-on.json`, CPU, color):

| Metric | Before | Vertical on | Python package |
| --- | --- | --- | --- |
| det F1 | 0.871 | 0.975 | 0.981 |
| line CER horizontal | 0.045 | 0.045 (identical output) | 0.032 |
| line CER vertical | 1.48 | 0.248 | 0.223 |
| page CER | 0.683 | **0.124** | 0.244 |
| orientation accuracy | 0.70 | 1.00 | 1.00 |
| latency p50 (CPU / WebGPU) | 208 ms | 212 ms / 111 ms | 148 ms |

With `ocrVertical` off, output is byte-identical to before. WebGPU output is byte-identical to the CPU's. With gray input, vertical CER is 0.233. Page CER beats the Python package because Firefly orders columns right-to-left.

Findings from this work (both pipelines):
- The detector sometimes returns the **same column twice** (2-3 pairs in 200 images), so the line is output twice. The Python package now drops a box that lies mostly inside a larger one (`_suppress_contained_boxes`): det precision 0.981 → 0.986 on synth and 0.949 → 0.954 on synth-v2, nothing else worse. A line inside a much thicker box (a bad box across several columns) is kept. Ported to Firefly (branch `fix/meiki-duplicate-lines`, `dropDuplicateLines`), where it matters more because Firefly's detection threshold is 0.4: on synth-v2, det precision 0.916 → 0.957, line CER 0.209 → 0.187, page CER 0.179 → 0.160, no metric worse (`bench/results/v2-hotaru-vertical-dedup.json`).
- Vertical lines often lose their **first character** even when the detected box covers it. That's the vertical recognizer, not the detector, so it's a model-side target. Measured in the Python package, it hits 37% of matched vertical lines on synth and 6% on synth-v2. Pipeline workarounds tried (none accepted):
  - *Black rows above the column in the tensor* (8/16/32 model px): vertical CER on synth 0.223 → 0.260 / 0.280 / 0.411. The model reads columns as starting at the tensor's top.
  - *Real image context above the column* (0.25-1 column width): recovers the first character (loss 37% → 4% at 1 width), but the model reads the space or panel border above as a junk glyph (`一`, `「`, `・`), so CER gets worse.
  - *Context plus dropping characters centred above the detected box*: synth vertical CER 0.223 → 0.219 at 1 width, but synth-v2 (the standard set) gets worse, 0.430 → 0.445. Rejected.
- The spurious horizontal boxes across column tops (see development.md) did not occur on this set, with either stretch or letterbox preprocessing.

## synth-v2: real text, more fonts, mostly small text

The standard set from now on. It needs the local corpora built first (`tools/synth/build_corpus.py`, see the generator's docstring) and the same font set; generate it with:

```bash
python tools/synth/generate.py --out bench/data/synth-v2 --count 400 --seed 0
```

There are 998 lines (344 vertical), split about evenly into small (<16 px), medium (16-24 px) and large text. Twelve fonts are used, including the user-installed ones. Baselines on CPU (`bench/results/v2-*.json`):

| Metric | Python package | Firefly | Firefly, vertical on |
| --- | --- | --- | --- |
| line CER | 0.213 | 0.687 | 0.209 |
| line CER horizontal / vertical | 0.072 / 0.430 | 0.064 / 1.35 | 0.064 / 0.387 |
| line CER small / medium / large | 0.281 / 0.138 / 0.144 | 0.488 / 0.469 / 0.490 | **0.239** / 0.130 / 0.136 |
| page CER | 0.274 | 0.574 | 0.179 |
| latency p50 | 124 ms | 175 ms | 162 ms |

Breaking down Firefly (vertical on) by size and screen width shows where small text fails:
- Small **horizontal** text is fine (CER 0.084). Small **vertical** text isn't (CER 0.53, with 17% of lines not detected).
- Small text on **2560-wide screens loses 28% of its lines** (CER 0.47), and on 1920-wide screens it loses 11%. The detector sees every screen shrunk to 960x544, so 12 px text on a 1440p screen becomes about 4.5 px. The fix to try first is detecting at native resolution (a window around the cursor, or tiles), not a bigger model.
- Firefly is ~30% slower than the Python package on the CPU. Firefly caps ONNX Runtime at 4 threads on purpose (so the game keeps its cores), while the package uses all of them.

### Experiment: a window around the cursor (`bench/cursor_eval.py`)

A pop-up dictionary only needs the line under the cursor. `cursor_eval.py` crops a window of native pixels around each line (960x544 is exactly the detector's input, so nothing shrinks) and scores that line, against `--full` (the same 988 lines from whole-screen reads). Firefly, vertical text on, CPU:

| | Full screen | 960x544 window |
| --- | --- | --- |
| small text: CER / undetected | 0.243 / 7.3% | 0.213 / **0.3%** |
| medium text | 0.131 / 3.8% | 0.133 / 2.3% |
| large text | 0.119 / 1.3% | 0.152 / 4.4% |
| latency p50 | 162 ms | 178 ms |

In window mode, by orientation: horizontal CER is 0.08 (large) and 0.11-0.12 (small); **vertical CER is 0.30-0.45 at every size**.

What this means:
- The window fixes **detection** of small text on large screens, but it hurts large text, slightly hurts small horizontal text (0.084 full screen), and is **not faster**: the detector always runs at 960x544, so a smaller read area saves nothing. It's not a clear win on its own. A version that detects small text only where the full-screen pass found none would be the next thing to try.
- The biggest remaining error source is the **vertical recognizer**, at any size and any detection. That's a model problem, and the clearest target for training a small replacement on the synthetic data (the "fewer parameters" goal).

## Vertical segment height

Columns taller than the vertical recognizer's input are read in overlapping segments. A sweep on the images with vertical text (78 in synth, 134 in synth-v2), CPU, vertical line CER:

| Split columns taller than | Segment height | Overlap | synth | synth-v2 |
| --- | --- | --- | --- | --- |
| 480 (old) | 420 (old) | 64 | 0.223 | 0.430 |
| 480 | 420 | 32 / 128 | 0.223 / 0.222 | 0.430 / 0.430 |
| 480 | 460 | 32-128 | 0.303 | 0.443 |
| 480 | 320 | 64 | 0.150 | 0.415 |
| 480 | 240 / 160 | 64 | 0.147 / 0.156 | 0.416 / 0.416 |
| **320** | **320** | **64** | **0.127** | **0.371** |
| 240 | 240 | 64 | 0.123 | 0.370 |

The recognizer reads short inputs much better than ones that fill its 480 pixels, both for the segments and for whole columns between 320 and 480. 240 is barely better than 320 and costs more segments (latency p50 on synth 152 vs 139 ms), so 320 was chosen. The overlap makes no difference. Ported to Firefly (branch `feat/meiki-vertical-segments`, stacked on the duplicate-line fix): synth-v2 vertical CER 0.387 → 0.327, page CER 0.160 → 0.141, horizontal unchanged (`bench/results/v2-hotaru-vertical-seg320.json`); latency +20 ms on synth, whose columns are tall. In the Python package, over the whole sets, line CER went 0.106 → 0.071 on synth and 0.209 → 0.191 on synth-v2 (small text 0.281 → 0.270), with horizontal text unchanged.

## synth-long: long horizontal lines

The standard sets have no horizontal line longer than about 30 characters, so long lines get their own set: 150 images, horizontal only, 40-80 characters per line (median 60), from a corpus of joined `corpus.txt` lines made by `bench/make_long_corpus.py`:

```bash
python bench/make_long_corpus.py --out bench/data/long-corpus.txt
python tools/synth/generate.py --out bench/data/synth-long --count 150 --seed 0 --vertical-ratio 0 \
    --corpus bench/data/long-corpus.txt
```

Cutting lines wider than 40 line-heights into overlapping pieces (`HREC_MAX_CHARS`), CPU, `bench/results/long-python.json`:

| `HREC_MAX_CHARS` | line CER | small / medium / large | line exact | latency p50 |
| --- | --- | --- | --- | --- |
| off (old behavior) | 0.445 | 0.430 / 0.444 / 0.509 | 0.064 | 143 ms |
| **40** (chosen, as in Firefly) | **0.076** | 0.038 / 0.106 / 0.173 | 0.406 | 179 ms |
| 30 | 0.071 | 0.033 / 0.102 / 0.166 | 0.419 | 194 ms |

Without splitting, a long line is squeezed into 960x32 and the recognizer's 48-character limit cuts it off. 30 is slightly better than 40 but costs another recognizer input per line. Firefly already splits at 40.

## Quantized models (CPU)

`tools/quantize/quantize.py` writes INT8 and FP16 variants of the three models (it needs `pip install onnx`), to score with `--det-model` / `--rec-model` / `--vrec-model`. On synth-v2, `CPUExecutionProvider`, each row against an FP32 run in the same session:

| Variant | Size (det / rec / vrec) | line CER | vertical | small | latency p50 |
| --- | --- | --- | --- | --- | --- |
| FP32 (current) | 14.5 / 18.6 / 12.9 MB | 0.191 | 0.371 | 0.270 | 133 ms |
| Dynamic INT8, MatMul/Gemm, all three | 10.3 / 11.1 / 5.5 MB | 0.301 | **0.688** | 0.371 | 121 ms |
| Dynamic INT8 incl. Conv, all three | 4.6 / 5.3 / 3.7 MB | 0.998 (detection breaks) | 1.00 | 1.00 | 553 ms |
| FP16, all three | 7.4 / 9.5 / 6.6 MB | 0.184 | 0.359 | - | 187 ms |
| Dynamic INT8 detector only | | 0.196 | 0.375 | 0.287 | +8 ms (158 → 166) |
| Dynamic INT8 horizontal recognizer only | | 0.192 | 0.371 | 0.268 | +1 ms (158 → 159) |

None is accepted:
- INT8 barely speeds anything up (these models are small, and much of their time goes to non-MatMul ops), the vertical recognizer breaks under it, and the detector loses small text. Static INT8 with calibration data might do better, but the gain to win is small.
- FP16 is even slightly more accurate, but on the CPU it's 40% slower (few float16 kernels). It's only worth trying on a GPU with fast float16; the user's GTX 1070 (Pascal) runs float16 far slower than float32, so not there either.

## Segmentation detector

The first trained detector (`small-s2-20k`, see [training.md](training.md#the-segmentation-detector)), loaded with `--det-model`, against the default D-FINE detector. Both runs use bicubic crops and were taken in the same session:

| | synth-v2 D-FINE | synth-v2 seg | synth D-FINE | synth seg | synth-long D-FINE | synth-long seg |
| --- | --- | --- | --- | --- | --- | --- |
| det_f1 | 0.9411 | **0.9965** | 0.9843 | **0.9990** | 0.9884 | **0.9974** |
| det_recall_small | 0.8754 | **0.9939** | 1.0000 | 1.0000 | 0.9956 | **1.0000** |
| line_cer | 0.1833 | **0.0936** | 0.0708 | **0.0502** | 0.0740 | **0.0693** |
| line_cer_horizontal | 0.0647 | **0.0227** | 0.0318 | **0.0128** | 0.0717 | **0.0690** |
| line_cer_vertical | 0.3643 | **0.2357** | 0.1264 | **0.1153** | - | - |
| line_cer_small | 0.2566 | **0.1251** | 0.0102 | **0.0077** | **0.0337** | 0.0427 |
| line_cer_large | 0.1202 | **0.0824** | 0.0706 | **0.0509** | 0.1729 | 0.1741 |
| line_exact | 0.5080 | **0.6483** | 0.6830 | **0.6908** | **0.4473** | 0.4370 |
| latency p50 (ms) | 135 | 135 | 147 | **117** | 187 | **171** |
| latency p95 (ms) | **177** | 209 | 190 | 193 | 245 | 249 |

What made the difference beyond the model:

- **Detection resolution** (`DET_SEG_MAX_SIDE`). The screen is scaled to a long side of at most 1600. (Smaller screens were not enlarged at the time; they now are, to 960: see below.) At 1280, stacked 9-12 px lines on a 2560x1440 screen merge (synth-long det_recall_small 0.974, line_cer 0.0995). 1600 fixes that, and native resolution adds almost nothing but costs 400 ms on 2560x1440 screens. Enlarging screens smaller than 1280 was mixed (worse on 800x600) and slower. On 1280-wide or smaller screens the seg detector costs ~35-70 ms less than D-FINE; on larger screens 1600 costs it about the same.
- **Vertical crop geometry** (`VREC_SEG_CROP`). Fed ground-truth boxes, the vertical recognizer scores CER 0.367; shifted left by 0.14 of the column width, 0.248. Wider or narrower than ground truth is much worse (0.55). D-FINE's columns already sit there; seg boxes are centred and 20% wider, so the vertical crop is moved and narrowed (vertical CER 0.419 -> 0.267 at the time). The horizontal recognizer is the opposite: it reads best from centred boxes ~0.1 thickness taller per side, which is what the seg boxes are, and trimming them cost a lot (0.033 -> 0.124).
- **Recognition is not what limits horizontal small text.** On ground-truth boxes, horizontal CER is 0.02-0.03 at 9-15 px; the remaining small-text error was detection and box placement. Vertical 9-12 px text stays at 0.37-0.40 even on ground-truth boxes, which is the vertical recognizer's limit.

**In Firefly** (branches `feat/meiki-bicubic-pieces` then `feat/meiki-seg-detector`; synth-v2, CPU, vertical text on; `bench/results/v2-hotaru-bicubic.json`, `v2-hotaru-seg.json`):

| | main | + bicubic pieces | + seg detector as `detect.onnx` |
| --- | --- | --- | --- |
| det_f1 | 0.958 | 0.958 | **0.998** |
| line_cer | 0.167 | 0.158 | **0.100** |
| line_cer_horizontal | 0.064 | 0.055 | **0.034** |
| line_cer_vertical | 0.327 | 0.321 | **0.235** |
| line_cer_small | 0.223 | 0.205 | **0.138** |
| line_cer_large | 0.113 | 0.115 | **0.088** |
| page_cer | 0.141 | 0.133 | **0.099** |

Firefly picks the detector kind from the model's outputs. With the shipped detector, its predictions are byte-identical before and after the seg-detector change. Bicubic costs ~1.3 ms more per line piece; the end-to-end latency difference was within noise (measured with training running).

Not the default yet. On real game screenshots this first detector boxed game art as text; the fine-tunes that fixed that are in the next section.

## Detectors on real screenshots and game footage

Synthetic screens are a proxy. Scored on real screenshots, the first segmentation detector (`small-s2-20k`) boxed game art as text: dithered backgrounds, outlined illustrations, pixel-art faces. The fine-tunes in [training.md](training.md#the-segmentation-detector) fix most of that. Two tools measure it:

- **`bench/det_eval.py <set> --det-model det-seg.onnx`** scores detection only: line boxes matched at IoU 0.5, and false boxes per screen.
  - The synthetic sets have exact labels: plain `det-val`, `det-val-art` on game-art backgrounds, and `det-val-ui` with UI icon rows and game lettering on every screen.
  - The held-out game is 150 Steins;Gate frames pseudo-labelled from the upstream detector's boxes (`training/pseudo_label.py --teacher-boxes --demote-persistent`). None of the detectors was trained on that game, but its labels favour the upstream detector.

  | Detector | Plain: F1 (false/screen) | Art: F1 (false/screen) | UI: F1 (false/screen) | Held-out game: F1 (false/frame) |
  | --- | --- | --- | --- | --- |
  | upstream D-FINE | 0.866 (0.97) | 0.825 (0.81) | **0.828 (1.50)** | its own labels |
  | `small-s2-20k` | 0.968 (0.60) | 0.251 (81.6) | 0.782 (5.74) | 0.312 (2.81) |
  | `det-art-ft` | **0.969 (0.57)** | **0.938** (0.97) | 0.809 (4.89) | 0.719 (0.35) |
  | `det-real-ft` | 0.965 (0.62) | 0.935 (1.03) | 0.807 (4.83) | **0.779 (0.14)** |

  On the UI set our detectors find much more of the text: recall 0.91 against D-FINE's 0.78, and 0.88 against 0.70 for 9-12 px. But they also box UI icons, which is the open item on the [roadmap](roadmap.md).
- **`bench/compare_real.py <folder> --out <dir> --b-det-model ... --b-vrec-model ...`** draws two pipelines' line boxes side by side and writes both readings to `report.md`, for screenshots without labels. On 23 real screenshots (games and desktop), these are the lines read with text, upstream pipeline against seg detector plus vertical student:

  | Screenshot | Upstream | `small-s2-20k` | `det-art-ft` | `det-real-ft` |
  | --- | --- | --- | --- | --- |
  | PC-98 dungeon (dithered art, one dialogue line) | 1 | 451 | 38 | 6 |
  | Nyanko Daisensou title screen | 4 | 97 | 13 | 17 |
  | Pixel-art visual novel | 4 | 23 | 9 | 4 |
  | Japanese Wikipedia, 2560x1440 | 64 (its limit) | 148 | 148 | 145 |
  | YouTube page with a game stream and live chat | 58 | 125 | 114 | 99 |

  On the Wikipedia page, `det-real-ft` with the vertical student read 1966 characters (1315 kana/kanji), against the upstream pipeline's 1186 (856). Those are counts, not accuracy: the page has no ground truth. Where the upstream pipeline still does better is large stylized logos and signs, and it doesn't box UI icons.

With the vertical student, `det-real-ft` scores synth-v2 line CER 0.032 against the upstream pipeline's 0.183 (`bench/results/v2-realft-vstudent.json` against `v2-python.json`).

## Vertical recognizer student

The first student from `training/rec/` (`vrec-60k`, best checkpoint at 50k iterations, 1.84 M parameters, about 2.5 hours on the GTX 1070), loaded with `--vrec-model`. Both runs were taken in the same session, with the CPU otherwise idle (`bench/results/v2-seg-teacher.json`, `v2-seg-vstudent.json`).

| | synth-v2 teacher | synth-v2 student | synth teacher | synth student |
| --- | --- | --- | --- | --- |
| line_cer_vertical | 0.2357 | **0.0429** | 0.1153 | **0.0167** |
| line_cer | 0.0936 | **0.0310** | 0.0502 | **0.0143** |
| line_cer_horizontal | 0.0227 | 0.0227 | 0.0128 | 0.0128 |
| line_cer_small | 0.1251 | **0.0378** | 0.0077 | 0.0077 |
| line_cer_large | 0.0824 | **0.0353** | 0.0509 | **0.0150** |
| line_exact | 0.6483 | **0.8277** | 0.6908 | **0.8728** |
| latency p50 (ms) | 134 | **124** | 116 | **105** |

Both use the seg detector. On its own validation set (`rec-val-v`), the student's CER is 0.029 against the teacher's 0.225. It misses the first character of a column on 0.8% of lines; the teacher misses it on 19.7%.

With the default D-FINE detector, the student also helps (synth-v2 vertical CER 0.364 -> 0.219, line CER 0.183 -> 0.136). Much less of its gain survives, though: D-FINE's columns are narrower and offset, and the student was trained on seg-style boxes.

## Real screenshots

Put screenshots in `bench/data/real/` (git-ignored, they're private), then pre-fill their labels from the current pipeline and correct them by hand:

```bash
python tools/label/prefill.py bench/data/real --vis
```

This writes `<stem>.json` next to every image that has none (`--overwrite` to redo), in the ground-truth format above, with each box and character on one line. `--vis` also draws the numbered line boxes into `bench/data/real/_vis/`. For each file: fix `text`, delete false lines, add missed ones (`text`, `bbox` and `is_vertical` are enough; `chars` is optional), keep `lines` in reading order, then set `meta.reviewed` to `true`. `evaluate.py` warns about files that are still unreviewed, because scoring the pipeline against its own unchecked output measures nothing.

## Hand-labelled real screenshots

20 of the user's real screenshots have line-level ground truth: `bench/data/real-game` (15 game screens: RPG dialogue, visual novels, title and menu screens, a dithered PC-98 game) and `bench/data/real-desktop` (5 desktop and web pages). Like all real screenshots here they're private and git-ignored, and nothing is trained on them. 122 game lines and 160 desktop lines; one vertical line.

The labels were pre-filled by `tools/label/prefill.py` and corrected line by line by Claude Code from the images. They have not been checked by a native reader. The rules:

- every line of readable Japanese or UI text is a line, including button labels, menus and copyright lines;
- furigana are left out (no detector here reads them as their own lines), and so are decorative Latin lettering and the numbers on badges and counters;
- a big stylized title is labelled when it's real text (a game's logo), so detectors that skip logos lose recall there.

Score them with `--iou 0.3` (hand-drawn boxes are looser than the detectors'). Page CER is box-free, so it's the fairest single number:

```bash
python bench/evaluate.py --data bench/data/real-game --provider CPUExecutionProvider --iou 0.3 \
    --det-model det-seg.onnx --vrec-model vrec.onnx --compare bench/results/seg/real-game-default.json
```

All seg rows use the vertical student (`vrec-60k`). "Old" is the seg post-processing before the fixes below: threshold 0.5, no band split, no fragment merge. "New" is the current code.

| Detector | Games: precision / recall | line CER | small CER | page CER | Desktop: precision / recall | line CER | small CER | page CER |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| upstream D-FINE | **0.924 / 0.902** | **0.180** | 0.274 | **0.180** | 0.853 / 0.831 | 0.281 | 0.484 | 0.290 |
| `det-real-ft`, old | 0.599 / 0.770 | 0.544 | 0.134 | 0.442 | 0.806 / 0.806 | 0.288 | 0.508 | 0.231 |
| `det-ui-ft`, old | 0.636 / 0.803 | 0.509 | 0.188 | 0.440 | 0.798 / 0.812 | 0.304 | 0.497 | 0.243 |
| `det-tight-ft` @10k, old | 0.678 / 0.811 | 0.496 | 0.183 | 0.436 | 0.834 / 0.819 | 0.253 | 0.477 | 0.244 |
| `det-real-ft`, new | 0.774 / 0.787 | 0.451 | 0.134 | 0.363 | 0.906 / 0.787 | 0.262 | 0.528 | 0.225 |
| `det-ui-ft`, new | 0.847 / 0.770 | 0.442 | 0.253 | 0.396 | 0.914 / 0.800 | 0.301 | 0.506 | 0.218 |
| `det-tight-ft` @10k, new | 0.864 / 0.836 | 0.247 | 0.194 | 0.216 | 0.921 / 0.800 | 0.252 | 0.452 | 0.204 |
| **`det-tight-ft` @4k, new** | 0.866 / 0.844 | 0.210 | 0.156 | 0.189 | **0.934** / 0.800 | 0.256 | 0.446 | 0.204 |
| `det-spaced-ft` @8k, new, with `vrec-ft` | 0.898 / 0.869 | 0.199 | 0.237 | 0.190 | 0.913 / 0.856 | 0.228 | 0.395 | 0.201 |
| `det-tight-ft` @4k, new, with `vrec-ft` and `hrec-latin` | 0.866 / 0.844 | 0.203 | 0.124 | 0.185 | **0.934** / 0.800 | 0.244 | 0.431 | 0.193 |
| `det-spaced2-ft` @6k, new, with `vrec-ft` and `hrec-latin` | 0.854 / 0.861 | 0.205 | **0.113** | 0.194 | 0.913 / 0.856 | 0.214 | 0.377 | 0.186 |
| **`det-icons-ft` @6k, new, with `vrec-ft` and `hrec-latin`** | 0.871 / 0.885 | 0.176 | **0.113** | **0.167** | 0.921 / **0.875** | **0.210** | **0.354** | **0.179** |

`det-tight-ft` @4k is that run's best.pt, chosen during training by mean validation F1, not by these screenshots. What the table shows:

- **Desktop:** the seg detector beats D-FINE: page CER 0.204 against 0.290. It finds slightly fewer lines (recall 0.800 against 0.831), but far fewer false ones (precision 0.934 against 0.853), and its lines read better at every size (medium text line CER 0.108 against 0.175).
- **Games:** the old seg pipeline lost badly. Most of the loss was two dense RPG dialogue screens whose rows sit closer than a quarter of a line height apart. Their kernels touch, so one box spanned three or four lines and the recognizer read nothing useful. Training on tight blocks (`--tight-ratio`, [training.md](training.md#the-segmentation-detector)) and splitting touching rows (`_split_bands`) together fix it. Neither does alone: the split on `det-real-ft` still leaves line CER at 0.451.
- **Where D-FINE still wins:** large stylized title logos (line CER on 24+ px game lines 0.110 against 0.126) and precision on busy title screens (cartoon faces boxed as characters). The seg detector reads small and medium game text better (small CER 0.156 against 0.274, medium 0.201 against 0.216).

The seg post-processing changes, on `det-tight-ft` @10k (games line CER 0.496 -> 0.247, desktop page CER 0.244 -> 0.204; synth-v2 unchanged, line CER 0.0332 -> 0.0326):

- **Band split** (`_split_bands`, `SEG_SPLIT_FRAC` 0.65): det-val-tight F1 0.801 -> 0.910 (fraction 0.35: 0.897, 0.5: 0.907, 0.8: 0.910), det-val-ui 0.929 -> 0.937, det-val 0.960 -> 0.965.
- **Fragment merge** (`_merge_row_fragments`, half a line height): helps every synthetic set and the held-out game at every threshold (held-out game F1 at threshold 0.5: 0.770 -> 0.825). A gap of a full line height hurts det-val-ui (0.950 -> 0.941), so half.
- **Threshold 0.7** (`SEG_CONF_THRESHOLD`; was 0.5): with the merge, F1 0.6 vs 0.7 is within 0.002 on the synthetic sets, and 0.7 has 20-40% fewer false boxes (det-val-ui 0.64 -> 0.42 per screen, det-val-art 0.58 -> 0.41).

The default D-FINE pipeline's `--dump-predictions` on `bench/data/synth` is byte-identical before and after these changes.

**In Firefly** (branch `feat/meiki-seg-detector` with the seg post-processing ported, `--hotaru`, CPU, vertical text on). The trained package is `training/package.py` with `det-tight-ft` @4k and `vrec-60k`; the horizontal recognizer stays upstream. The `hrec-latin` rows use the horizontal student and `vrec-ft` (`bench/results/seg/real-*-hotaru-*.json`):

| | Games: line CER | page CER | det recall | Desktop: line CER | page CER | det precision |
| --- | --- | --- | --- | --- | --- | --- |
| Firefly as shipped (D-FINE) | **0.134** | **0.141** | **0.967** | 0.265 | 0.281 | 0.852 |
| Firefly with the trained package | 0.203 | 0.185 | 0.836 | 0.265 | 0.211 | **0.934** |
| Firefly with `det-spaced-ft` @8k (candidate) | 0.213 | 0.202 | 0.844 | 0.235 | 0.204 | 0.914 |
| Firefly with `det-tight-ft` @4k and `hrec-latin` | 0.200 | 0.184 | 0.836 | 0.243 | 0.193 | **0.934** |
| Firefly with `det-spaced2-ft` @6k and `hrec-latin` | 0.207 | 0.200 | 0.852 | 0.215 | 0.186 | 0.914 |
| **Firefly with `det-icons-ft` @6k and `hrec-latin` (the package now)** | 0.185 | 0.180 | 0.852 | **0.207** | **0.179** | 0.921 |
| Firefly as shipped, recognizers replaced by `hrec-latin` and `vrec-ft` | 0.144 | 0.153 | **0.967** | 0.245 | 0.270 | 0.852 |
| meikiocr, same models | 0.210 | 0.189 | 0.844 | 0.256 | 0.204 | 0.934 |

Firefly as shipped reads games much better than this repo's upstream pipeline (page CER 0.141 against 0.180), so in Firefly the trained detector wins on desktop pages but loses on games. Most of the game loss (54 page errors) is on a few screens. On three, it joins separate items on one row into one box: the AUTO / SKIP / LOG buttons, a speaker's name and their line, a shop sign and the logo beside it. Its map stays high across those gaps, as it would across word spaces in Latin text, so that needs training data with spaced items labelled as separate lines, not post-processing. On a busy title screen it misses the stylized logo and boxes cartoon faces.

The horizontal student `hrec-latin` ([training.md](training.md#recognizer-students)) helps with the seg detector (against the same detector and `vrec-ft` with the upstream horizontal recognizer: games page CER 0.186 -> 0.184, desktop 0.211 -> 0.193, games small-text line CER 0.145 -> 0.118) but not with Firefly's D-FINE boxes on games (0.141 -> 0.153): most of that loss is one dense RPG screen where it adds voicing marks (こ -> ご, た -> だ), plus a run of dots it drops. On desktop it helps with either detector.

The spaced-row detector rounds (`det-spaced-ft`, `det-spaced2-ft`, [training.md](training.md#the-segmentation-detector)) keep trading game screens for desktop pages: `det-spaced2-ft` @6k has the best desktop numbers in both engines but reads games worse than `det-tight-ft` @4k (Firefly page CER 0.200 against 0.184). The three join screens didn't get better: two of them join items through the icons beside each label.

`det-icons-ft`, trained on rows with an icon before each item, is the first round better than `det-tight-ft` @4k on both sets in both engines (Firefly: games page CER 0.184 -> 0.180, desktop 0.193 -> 0.179; meikiocr: games 0.185 -> 0.167, now below the upstream pipeline's 0.180). Its gain on games is spread over many screens; the AUTO / SKIP / LOG bar is still one box. In Firefly it reads one screen (a Skyrim crafting menu) much worse than meikiocr with the same models, 25 wrong characters against 14: short items (皮, 革, 軽装) are missing and numbers are lost (防御18 -> 防御:). The preprocessing is the same in both, so the cause isn't known yet.

A smaller fragment-merge gap on `det-icons-ft` (0, 0.15, 0.3 line heights instead of 0.5): games line CER 0.176 -> 0.163 and recall 0.885 -> 0.902, page CER unchanged (0.167); desktop line CER 0.210 -> 0.254-0.264, page CER 0.178-0.181. It stays at 0.5.

## Upstream against the new models

rtr46's models against the trained ones, Firefly's Desktop pages models in `models/meiki-desktop/` (`det-icons-ft`, `hrec-latin` and `vrec-ft`, from `training/package.py`), with each half also swapped in alone. The runs were one session on one PC (Ryzen 5 1600, GTX 1070), on the CPU unless a column says GPU, with vertical text on in Firefly. The README's "trust me bro benchmarks" come from here. The summaries, without per-screen data, are in `bench/results/models.json`.

| Package | Detector | Recognizers |
| --- | --- | --- |
| `upstream` | rtr46's (D-FINE, 960x544) | rtr46's |
| `newdet` | `det-icons-ft` (segmentation) | rtr46's |
| `newrec` | rtr46's | `hrec-latin`, `vrec-ft` |
| `new` | `det-icons-ft` | `hrec-latin`, `vrec-ft` (Firefly's `models/meiki-desktop/`) |

Sizes and parameters (the ONNX initializers):

|  | Detector | Horizontal recognizer | Vertical recognizer | Total |
| --- | --- | --- | --- | --- |
| upstream | 14.5 MB, 3.55 M | 18.6 MB, 4.57 M | 12.9 MB, 3.15 M | 46.0 MB |
| newdet | 3.9 MB, 0.97 M | 18.6 MB, 4.57 M | 12.9 MB, 3.15 M | 35.4 MB |
| newrec | 14.5 MB, 3.55 M | 7.7 MB, 1.84 M | 7.6 MB, 1.84 M | 29.7 MB |
| new | 3.9 MB, 0.97 M | 7.7 MB, 1.84 M | 7.6 MB, 1.84 M | 19.1 MB |

The hand-labelled real screenshots ([above](#hand-labelled-real-screenshots), `--iou 0.3`), in meikiocr:

|  | Games: page CER | line CER | small CER | recall | Desktop: page CER | line CER | small CER | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| upstream | 0.180 | 0.180 | 0.274 | **0.902** | 0.290 | 0.281 | 0.484 | 0.831 |
| newdet | 0.180 | 0.186 | 0.140 | 0.885 | 0.190 | 0.225 | 0.379 | **0.875** |
| newrec | 0.170 | **0.167** | 0.167 | **0.902** | 0.275 | 0.269 | 0.473 | 0.831 |
| new | **0.167** | 0.176 | **0.113** | 0.885 | **0.179** | **0.210** | **0.354** | **0.875** |

In Firefly:

|  | Games: page CER | line CER | small CER | recall | Desktop: page CER | line CER | small CER | recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| upstream | **0.141** | **0.134** | 0.118 | **0.967** | 0.281 | 0.265 | 0.482 | 0.825 |
| newdet | 0.184 | 0.189 | 0.129 | 0.861 | 0.193 | 0.228 | 0.392 | **0.875** |
| newrec | 0.153 | 0.144 | **0.091** | **0.967** | 0.270 | 0.245 | 0.471 | 0.825 |
| new | 0.180 | 0.185 | 0.108 | 0.852 | **0.179** | **0.207** | **0.337** | **0.875** |

On synth-v2 (default `--iou`), in meikiocr:

|  | synth-v2: page CER | horizontal CER | vertical CER | small CER | recall |
| --- | --- | --- | --- | --- | --- |
| upstream | 0.156 | 0.065 | 0.364 | 0.257 | 0.929 |
| newdet | 0.097 | 0.032 | 0.244 | 0.133 | **0.992** |
| newrec | 0.075 | 0.026 | 0.195 | 0.157 | 0.929 |
| new | **0.006** | **0.011** | **0.009** | **0.012** | **0.992** |

In Firefly:

|  | synth-v2: page CER | horizontal CER | vertical CER | small CER | recall |
| --- | --- | --- | --- | --- | --- |
| upstream | 0.133 | 0.055 | 0.321 | 0.205 | 0.958 |
| newdet | 0.102 | 0.041 | 0.242 | 0.140 | **0.994** |
| newrec | 0.038 | 0.014 | 0.111 | 0.086 | 0.960 |
| new | **0.005** | **0.012** | **0.008** | **0.013** | 0.993 |

The new models were trained on screens from the same generator, fonts and text corpus as synth-v2 (other seeds), so synth-v2 overstates them. It's here as a check that nothing broke, and because it's the only set with vertical text (344 columns).

Speed is the median ms per screen on the real sets. It's pooled over passes 2-4 of each set, so every screen size had been seen once (on the GPU, each new size compiles shaders). Firefly's GPU is ONNX Runtime's WebGPU and reads the same text as its CPU. A single pass of 5 desktop pages varies by up to ~25%, which is why the passes are pooled.

|  | meikiocr CPU: game | meikiocr CPU: desktop | Firefly CPU: game | Firefly CPU: desktop | Firefly GPU: game | Firefly GPU: desktop |
| --- | --- | --- | --- | --- | --- | --- |
| upstream | 197 | 738 | 259 | 804 | 128 | 357 |
| newdet | 217 | 826 | 304 | 730 | 140 | 351 |
| newrec | **173** | **568** | **186** | **524** | **85** | 173 |
| new | 179 | 604 | 208 | 537 | 89 | **159** |

What it shows:

- **Size:** 19.1 MB and 4.65 M parameters against 46.0 MB and 11.27 M.
- **Desktop pages:** the new models are the best in both engines (page CER 0.290 -> 0.179 in meikiocr, 0.281 -> 0.179 in Firefly). The detector does most of it (`newdet` 0.190 / 0.193), and the recognizers add the rest.
- **Games:** better in meikiocr (0.180 -> 0.167), worse in Firefly (0.141 -> 0.180). Firefly reads rtr46's detector's boxes better than meikiocr does (see the roadmap), and swapping only the detector costs 0.141 -> 0.184 there (recall 0.967 -> 0.861). Swapping only the recognizers costs 0.141 -> 0.153.
- **Small text** (line CER, under 16 px): better everywhere: games 0.274 -> 0.113 in meikiocr and 0.118 -> 0.108 in Firefly; desktop 0.484 -> 0.354 and 0.482 -> 0.337.
- **Speed:** the new recognizers are the faster half; the new detector alone is a little slower on games, because it reads the screen at up to 1600 px instead of 960x544. Together, on games: 197 -> 179 ms in meikiocr, 259 -> 208 ms in Firefly's CPU, 128 -> 89 ms on its GPU. On desktop pages: 738 -> 604, 804 -> 537 and 357 -> 159 ms.
- **A held-out game reads worse:** on Steins;Gate (`training/pseudo/val-steinsgate-tt`, 150 frames from a video never trained on, no hand labels), the new recognizers misread the dialogue font (に -> I, と -> ど, そ -> マ), where rtr46's read it almost perfectly. Measured as edit distance to rtr46's page text (rtr46's own reads checked by eye on 8 frames; AUTO-button reads left out): `newdet` 0.180, `newrec` 0.305, `new` 0.297 of rtr46's 2110 characters. The 15 labelled game screens don't show this, so they don't cover enough game fonts.
- **GPU memory** (Firefly's server, dedicated memory from Windows' GPU counters, after warm-up and all the reads): `upstream` 1.26 GB, `newdet` 1.65 GB, `newrec` 1.82 GB, `new` 1.90 GB. That's worse, and the recognizers add the most.

To redo it, score each package (a folder with `detect.onnx`, `recognize.onnx` and `recognize-vertical.onnx`) on each set. Name the reports `<engine>_<device>_<package>_<set>_p<pass>.json` and run the real sets four times:

```bash
python bench/evaluate.py --data bench/data/real-game --provider CPUExecutionProvider --iou 0.3     --det-model new/detect.onnx --rec-model new/recognize.onnx --vrec-model new/recognize-vertical.onnx     --out bench/results/seg/tmbb/meikiocr_cpu_new_real-game_p1.json
# Firefly: the package's files in its models/meiki/, a scratch server (see "Scoring Firefly"), --hotaru URL
python bench/compare_models.py bench/results/seg/tmbb --package upstream=DIR --package newdet=DIR     --package newrec=DIR --package new=DIR --out bench/results/models.json
python bench/compare_shots.py bench/data/real-game/011.jpg --package "rtr46's models=DIR"     --package "new models=DIR" --out docs/images/benchmark/game-menu.jpg
```

## Held-out game frames

55 frames from three games that no model here was trained on, 160 lines:
- 20 from Final Fantasy Resonance and 20 from The Legend of Zelda: Ocarina of Time (remake), from the user's gameplay videos (`bench/data/gameplay-videos`). The frames are 12-15 s apart and picked evenly over time among those where either pipeline found Japanese text.
- 15 Steins;Gate ELITE dialogue frames from the held-out video.

They're in `bench/data/real-heldout` (git-ignored). Claude Code labelled them from both pipelines' boxes and checked every line against the image, with the rules above. Frames that turned out to have no real text (only HUD hearts and icons) were swapped for the next candidate. The uploader's "Cinematic Gameplay" watermark is an `ignore` region: a predicted line mostly inside one isn't scored (`evaluate.py`), since no game shows it.

meikiocr, CPU, `--iou 0.3`. The last three columns are page CER per game:

| | page CER | line CER | large text CER | det recall | det precision | Final Fantasy | Zelda | Steins;Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `upstream` | **0.131** | **0.096** | **0.024** | **0.981** | **0.858** | **0.120** | 0.426 | **0.027** |
| `newdet` | 0.189 | 0.167 | 0.080 | 0.869 | 0.827 | 0.129 | 0.559 | 0.106 |
| `newrec` | 0.237 | 0.202 | 0.137 | 0.981 | 0.858 | 0.126 | **0.411** | 0.279 |
| `new` | 0.264 | 0.240 | 0.159 | 0.869 | 0.827 | 0.125 | 0.551 | 0.291 |

- rtr46's models are the best on games nothing was trained on. The 15 labelled game screenshots (`real-game`) didn't show this: there, the new package was ahead in meikiocr (0.167 against 0.180). This set is the yardstick for game training from now on.
- Final Fantasy's clean dialogue font reads about the same with every package (0.120-0.129).
- Steins;Gate: the new recognizers misread its font (0.027 -> 0.279). The new detector adds a little (0.106).
- Zelda is hard for all of them: HUD hearts and icons boxed as text, large stylized boss names (キングドドンゴ), button prompts next to their glyphs.
- Not yet run in Firefly.

Side-by-sides of every frame, with rtr46's models on the left and the new ones on the right. `compare_shots.py` outlines the ignore regions in grey and leaves their boxes out, as `evaluate.py` does, so each header's page CER matches that frame in the report:

```bash
python bench/compare_shots.py bench/data/real-heldout/*.jpg --package "rtr46's models=DIR" \
    --package "new models=DIR" --text 8 --out training/release/tmbb/shots/heldout
```

### A harder held-out game: Taiko no Tatsujin

`bench/data/real-heldout-taiko` (git-ignored) holds 20 frames of a Taiko no Tatsujin let's play, spread evenly over its 28 minutes (one every 12 s, `tools/capture/collect.py`). It's kept apart from `real-heldout` so the numbers above stay comparable.

The game is a stress test:
- vertical song titles in heavy outlined lettering, side by side in the song lists;
- lyrics, scores and judgement popups over loud patterns;
- quiz screens with four player panels.

It has 201 lines (41 vertical) and 35 ignore regions. The labels follow the rules above, plus:
- **Left out:** the ドン/カッ note markers, scores, combo counts, quiz points and timers, the 1P-4P tags, and the 魂 / 新 / 福 badges. These are treated like button glyphs and counters.
- **Decoration:** repeating background patterns (祭, the umbrella banners, music waveforms). A box there counts as a false line.
- **Ignore regions:** titles set as vertical Latin, which neither recognizer reads sideways (Ridge Racer, SEKAI NO OWARI); titles hidden behind the drums or arrows or cut by the screen edge; and text fading in or out mid-animation.
- **Reading order:** lines are placed in the pipeline's own order (`_reading_order`). Each song-list column is a block of its own, ordered by its top edge, so a few pixels' difference in where a predicted column starts can reorder the page. Here line CER is the steadier number.

meikiocr, CPU, `--iou 0.3`:

| | page CER | line CER | vertical line CER | det recall | det precision |
| --- | --- | --- | --- | --- | --- |
| `upstream` | 0.763 | 0.751 | 0.679 | 0.736 | 0.578 |
| `newdet` | 0.716 | 0.719 | | **0.861** | **0.715** |
| `newrec` | 0.701 | 0.636 | | 0.736 | 0.578 |
| `new` | **0.638** | **0.610** | **0.341** | **0.861** | **0.715** |

- On this game the new models win everywhere, the reverse of the three games above.
- The vertical student reads the stylized vertical titles twice as well (line CER 0.679 -> 0.341).
- The new detector finds more lines and boxes less decoration. It still boxes the waveforms as "WwWw", but rtr46's detector misses whole title columns.
- So rtr46's models aren't the better reader on every game. That's why their labels are trusted only on training frames that resemble the games they read well (`pseudo_label.py --teacher-authority`, [training.md](training.md)).

## Readers alone: fonts they have and haven't seen

`bench/evaluate.py --gt-boxes` scores the recognizers without a detector. They read the labelled line boxes, widened 0.1 of the line's thickness on every side, as the segmentation detector boxes lines and as `training/rec` validates. Detection errors can't blur a comparison of readers. It runs on the Python engine only.

Two synthetic sets with exact labels, horizontal only, JPEG, same generator settings (`tools/synth/generate.py --count 300 --vertical-ratio 0.0 --jpeg`):
- `rec-test-seen` (`--seed 7001`): the 12 fonts the current students trained on.
- `rec-test-unseen` (`--seed 7000`, 757 lines, 7,450 characters): 7 free fonts kept in `tools/synth/fonts/test-only/` and never trained on. One per style: DotGothic16 (pixel), Dela Gothic One (heavy), Yuji Syuku (brush), Yomogi (handwritten), Hachi Maru Pop (pop), Shippori Mincho Bold, Zen Kaku Gothic New Black.

Their texts are excluded from training like every `bench/data` set's. CPU, `--iou 0.3`, character error rate per line (share of lines read exactly):

| | `rec-test-seen` | `rec-test-unseen` | real-heldout | real-game | real-desktop | Taiko |
| --- | --- | --- | --- | --- | --- | --- |
| rtr46's readers | 0.026 (0.844) | **0.048 (0.732)** | **0.039 (0.738)** | **0.099 (0.672)** | 0.192 (0.331) | 0.384 (0.403) |
| `hrec-latin` / `vrec-ft` | **0.005 (0.962)** | 0.076 (0.626) | 0.129 (0.650) | 0.171 (0.443) | **0.181 (0.375)** | **0.367 (0.318)** |

- On fonts it trained on, the student is five times more accurate than rtr46's reader. On fonts it hasn't seen, its error is 15 times higher, while rtr46's only doubles. It learned its 12 fonts rather than the characters, and that is the Steins;Gate dialogue failure (79% of characters right against rtr46's 98%).
- So the next recognizer round changes only the fonts: 34 instead of 12 (`hrec-fonts`, [training.md](training.md#recognizer-students)). `rec-test-unseen` is its yardstick, with exact labels and enough characters to see a 0.5% change. The 21 Steins;Gate dialogue lines can't show that.

## The next Desktop pages set: run C's detector and R4's reader

The candidate on Firefly's branch `feat/desktop-detector-icons` has two parts ([training.md](training.md)):
- the detector is `det-auth-tbj-ft` (run C), taught by rtr46's models on the training games what isn't text and which Japanese lines it missed;
- the horizontal reader is `hrec-r4` (R4, retrained under the stricter benchmark guard): 34 fonts, then a short fine-tune on real lines from the training games and from other Steins;Gate frames;
- the vertical reader is `vrec-ft`, as before.

Same size and graphs as the shipped set (19.1 MB). Page CER, CPU, `--iou 0.3`:

| | game screenshots | desktop pages | held-out games | Taiko |
| --- | --- | --- | --- | --- |
| meikiocr, rtr46's models | 0.180 | 0.290 | **0.131** | 0.763 |
| meikiocr, shipped Desktop pages set | 0.167 | 0.179 | 0.264 | 0.638 |
| meikiocr, run C + `hrec-latin` | 0.172 | **0.178** | 0.246 | 0.656 |
| meikiocr, **run C + R4** | **0.164** | 0.179 | 0.185 | **0.624** |
| Firefly, rtr46's models | **0.141** | 0.281 | | |
| Firefly, shipped Desktop pages set | 0.180 | **0.179** | 0.267 | **0.689** |
| Firefly, run C + `hrec-latin` | 0.187 | 0.180 | 0.246 | 0.745 |
| Firefly, **run C + R4** | 0.177 | 0.182 | **0.185** | 0.730 |

- On games no model trained on (FF, Zelda, Steins;Gate; Steins;Gate is a seen game for R4), page CER falls by about a third, 0.264 -> 0.185. rtr46's models are still ahead there in meikiocr (0.131).
- Desktop pages hold, and in meikiocr the candidate is the best of the four on game screenshots and Taiko. In Firefly, Taiko's stylized song lists read worse than with the shipped set; that's run C's detector.
- Reader alone, held-out dialogue: FF 99.6%, Zelda 100%, Steins;Gate 94.3% of characters right. `hrec-latin` gets 99.6 / 100 / 78.7%, rtr46's reader 98.3 / 100 / 95.8%.

### Which part costs what: the swap test

Every labelled frame read by the four detector x reader pairs, meikiocr, CPU (reports and pictures are private, from a scratch script; the pairs are `bench/evaluate.py --det-model ... --rec-model ...`). Page CER:

| | rtr46's detector + rtr46's reader | rtr46's detector + R4 | run C + rtr46's reader | run C + R4 |
| --- | --- | --- | --- | --- |
| Final Fantasy | 0.120 | 0.129 | 0.122 | **0.114** |
| Zelda | 0.426 | **0.380** | 0.490 | 0.498 |
| Steins;Gate | **0.027** | 0.099 | 0.115 | 0.134 |
| Taiko | 0.763 | 0.698 | 0.711 | **0.624** |
| game screenshots | 0.180 | **0.162** | 0.180 | 0.164 |
| desktop pages | 0.290 | 0.277 | 0.194 | **0.179** |

- Zelda's loss is run C's detector: it boxes the hearts (read as dots or zeros) and stretches a line's box over the button icon beside it.
- Steins;Gate's is the UI, not the dialogue, which every pair reads right on the frames checked. 9.4% of its labelled characters are "AUTO" and the stylized "YOU GOT TIPS": run C misses AUTO and R4 misreads both, even in rtr46's boxes. Run C also misses the large painted sign on one frame.
- Desktop pages are run C's win, game screenshots R4's.

Round 9 ([training.md](training.md#recognizer-students)) added detector E and readers R5, R6 and R6L. The readers stay within 0.005 of R4 everywhere. Detector E with R4 against run C with R4:

| | game screenshots | desktop pages | held-out games | Taiko |
| --- | --- | --- | --- | --- |
| run C + R4 | **0.164** | 0.179 | 0.185 | **0.624** |
| E + R4 | 0.171 | 0.180 | **0.176** | 0.651 |

## The user's own desktop: real-desktop2

`real-desktop` has 5 pages, and one of them (an old installer window with 9 px text) carries most of its errors, so it can't steer desktop work. Desktop is Firefly's main use case, so `bench/data/real-desktop2` is 23 pages of the user's own desktop:
- Japanese Wikipedia articles (sidebars, tables, citation marks);
- a prefecture's tourism site (banners, news lists);
- X in English (timelines, trends, embedded media);
- the EDRDG/JMdict pages (mixed English and Japanese entries);
- a search results page.

Like every set in `bench/data` it's private, git-ignored and never trained on.

How it was made:
- **Capture:** `tools/capture/collect.py screen` saved the screen every 3 s while the user browsed (`bench/data/desktop-raw`, 83 frames).
- **Picking:** 25 distinct screens were picked by eye. Each was cut to its most text-dense 800x500 window at native size, scored by how much text both pipelines read there.
- **Draft labels:**
  - Boxes come from both pipelines, matched at IoU 0.3 and averaged.
  - Each box is read by three readers: rtr46's, R4 and the second teacher at full size.
  - Two agreeing readings give the draft text.
- **Correction by hand:** every line crop was read with the three readings beside it. Wrong text was fixed and junk boxes (icons, cut-off rows) dropped. Missed lines were added, and tiny or faded text became `ignore` regions; a label mostly inside one isn't judged, as `evaluate.py` treats predictions.
- **Dropped pages:** two of the 25. One was the same screen twice; the other was an English-only VS Code window.
- **Result:** 23 pages, 651 lines, 12,012 characters (8,730 in lines with kana or kanji).
- **Style rules:**
  - spaces are left out, as in the other real sets;
  - lines cut by the crop edge are labelled as far as they're visible;
  - each page's lines are in the pipeline's own reading order (`_reading_order` on the labelled boxes).

Caveat: the draft text came from the models. Where all three made the same mistake and the crop was hard to read, a wrong label can have survived the check.

CPU, `--iou 0.3`, meikiocr:

| | page CER | line CER | small text (under 16 px) line CER | Japanese lines CER | Latin-only lines CER |
| --- | --- | --- | --- | --- | --- |
| rtr46's models | 0.173 | 0.169 | 0.169 | 0.133 | 0.262 |
| run C + R4 (Desktop pages set) | 0.117 | 0.102 | 0.103 | 0.067 | **0.185** |
| run C + R7 (citation marks) | **0.110** | **0.095** | **0.098** | **0.057** | |
| run C + R6 | 0.116 | 0.102 | 0.104 | | |
| detector E + R4 | 0.120 | 0.107 | 0.111 | | |
| rtr46's detector + R4 | 0.139 | 0.132 | 0.121 | | |
| run C + rtr46's reader | 0.137 | 0.126 | 0.130 | | |

Readers alone (the labelled boxes, widened 0.1 of the line's thickness): rtr46's reader 0.110 line CER (47.5% of lines exact), R4 0.095 (50.1%), R6 0.093 (51.0%), R7 **0.082** (54.4%). In Firefly, page CER is 0.116 with R4 and 0.110 with R7.

- On the user's own desktop the new set reads about a third fewer characters wrong than rtr46's models. Each half helps: swapping in either the new detector or the new reader alone recovers part of the gain.
- In lines with Japanese:
  - kana and kanji are 1.2% wrong (rtr46's models 4.3%);
  - punctuation and symbols are 20% wrong (33%);
  - Latin letters and digits are 11% wrong (16%).
- More than half of the symbol errors are `[` and `]`: Wikipedia's small raised citation marks (`[58]`), which both readers drop or misread. Recognizer round 10 ([training.md](training.md#recognizer-students)) draws such marks into synthetic lines. With it (R7), bracket errors fall from 82 to 12 and Japanese lines from 6.7% to 5.7% wrong; the other real sets hold.
- Line CER is the steadier number here. Page CER joins every line in reading order, and on pages with a sidebar a slightly different box can change how sidebar entries interleave with the article. On d21, the new set's lines carry 46 errors but its page score counts 109.
- Merged boxes are rare: each detector makes two boxes that swallow several labelled rows. Run C's one on d03 joins three body lines with the calligraphy image beside them.

## Rules for changes

1. Pipeline refactors: `--dump-predictions` output must be byte-identical before and after.
2. Behavior changes: include the `--compare` table against `bench/results/baseline.json` in the PR or commit description. Don't regress `line_cer_horizontal` to win on vertical.
3. Replace `baseline.json` only when a change is accepted, and say so in the commit.
4. Synthetic data is a proxy. Before trusting a large improvement, confirm it on real screenshots (`bench/data/real/`, same JSON format).
