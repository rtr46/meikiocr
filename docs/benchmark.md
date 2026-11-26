# Benchmark

Every pipeline or model change should be measured, not eyeballed. The benchmark has three parts:

| Part | Path | Role |
| --- | --- | --- |
| Synthetic data generator | `tools/synth/generate.py` | Renders Japanese text with exact ground truth |
| Scorer | `bench/evaluate.py` (+ `bench/metrics.py`) | Runs `MeikiOCR` over a dataset and computes metrics |
| Reports | `bench/results/*.json` | Committed summaries to compare against |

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

`bench/data/` is git-ignored. Regenerate it with the command above. On Windows, prefix commands with `PYTHONIOENCODING=utf-8` (or set it globally) if Japanese text causes `UnicodeEncodeError` in the console.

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

`--dump-predictions FILE` also writes the raw `run_ocr` output per image. Diffing two dumps is the strictest way to show that a refactor changed nothing.

## Baseline (upstream models, CPU)

`bench/results/baseline.json`: 200 images (`--seed 0`, Windows system fonts), `CPUExecutionProvider`:

| Metric | Value |
| --- | --- |
| det F1 | 0.981 |
| line CER (all / horizontal / vertical) | 0.110 / 0.032 / 0.223 |
| line exact | 0.591 |
| page CER | 0.244 |
| latency p50 / p95 | ~150 ms / ~190 ms |

What it shows: horizontal text is in good shape. Vertical text is about 7x worse. In tightly packed vertical blocks, the detector also emits horizontal boxes across the tops of the columns, and the first character of each column is often lost. Page CER is high partly because vertical columns are output in top-edge order instead of right-to-left.

## Rules for changes

1. Pipeline refactors: `--dump-predictions` output must be byte-identical before and after.
2. Behavior changes: include the `--compare` table against `bench/results/baseline.json` in the PR or commit description. Don't regress `line_cer_horizontal` to win on vertical.
3. Replace `baseline.json` only when a change is accepted, and say so in the commit.
4. Synthetic data is a proxy. Before trusting a large improvement, confirm it on real screenshots (`bench/data/real/`, same JSON format).
