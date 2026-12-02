# How the distillation workflow is set up

The **teacher** is the upstream meikiocr models: the D-FINE detector and the two recognizers (3.2-4.6 M parameters each). The **students** are the smaller models trained in `training/` on the local GTX 1070.

The teacher's role is narrower than "distillation" usually suggests. The students learn mostly from **synthetic data with exact labels**, not from the teacher's outputs. The teacher supplies three things: the vocabulary and output format, a score to beat, and labels for real game footage, the one thing synthetic data can't show.

## Diagram

```
                     ┌───────────────────────────────────────────┐
                     │  TEACHER: upstream meikiocr models         │
                     │  D-FINE detector + 2 recognizers (3-4.6 M) │
                     └──┬──────────────────┬───────────────────┬──┘
                        │                  │                   │
        (1) vocabulary  │  (2) score to    │   (3) pseudo-labels on
        + output format │      beat        │       real game footage
                        ▼                  │                   ▼
 ┌──────────────────────────┐              │   ┌──────────────────────────────┐
 │ SYNTHETIC DATA           │              │   │ tools/capture/collect.py     │
 │ (exact labels)           │              │   │  frames from play / videos   │
 │                          │              │   │ training/pseudo_label.py     │
 │ tools/synth/screens.py   │              │   │  → the teacher reads them,   │
 │  full screens for the    │              │   │    whole and in tiles        │
 │  detector, optionally on │              │   │  → box label: teacher fairly │
 │  game-art backgrounds,   │              │   │    sure + student agrees     │
 │  with UI icons and game  │              │   │  → text label: both read the │
 │  lettering               │              │   │    same text, confidently    │
 │ training/rec/data.py     │              │   │  → the rest: "ignore"        │
 │  single lines, cut with  │              │   │  one game held out (val)     │
 │  the pipeline's own code │              │   │                              │
 └────────────┬─────────────┘              │   └──────────────┬───────────────┘
              │ ~70% of detector training, │                  │ --pseudo-dir
              │ all of recognizer training │                  │ --pseudo-ratio 0.3
              ▼                            │                  ▼
 ┌──────────────────────────────────────┐  │      ┌─────────────────────────┐
 │ STUDENTS (GTX 1070)                  │◄─┼──────┤ ~1130 frames, 4 videos  │
 │  det/  segmentation detector  0.98 M │  │      └─────────────────────────┘
 │  rec/  vertical recognizer    1.84 M │  │                  ▲
 │  rec/  horizontal recognizer  1.84 M │──┼──────────────────┘
 └────────────┬─────────────────────────┘  │   the current student is the
              │ every 2000-5000 iterations │   second opinion (--agree-*)
              ▼                            ▼
 ┌─────────────────────────────────────────────────────┐
 │ VALIDATION                                           │
 │  detector: plain, game-art and UI screens (exact     │
 │   labels) and a held-out game; best.pt by mean F1    │
 │  recognizers: through meikiocr's own code path, the  │
 │   teacher scored on the same boxes first             │
 │   (vertical: teacher CER 0.225, student 0.029)       │
 └────────────┬────────────────────────────────────────┘
              │ best.pt
              ▼
 ┌──────────────────────────────┐     ┌──────────────────────────────────────┐
 │ export.py → ONNX             │────►│ DROP-IN REPLACEMENT                  │
 │  PyTorch parity check;       │     │  meikiocr: MeikiOCR(det_model=...,   │
 │  recognizers keep the        │     │            vrec_model=...)           │
 │  teacher's contract and      │     │  Firefly:   models/meiki/*.onnx       │
 │  metadata (crop "0,0")       │     │  scored with bench/evaluate.py,      │
 │                              │     │  det_eval.py, compare_real.py        │
 └──────────────────────────────┘     └──────────────────────────────────────┘
```

## What the teacher supplies

1. **Vocabulary and output format.**
   - `training/rec/vocab.py` reads the teacher's `char_code_lut` (4372 code points), and the recognizer students use the same class list.
   - They keep the same ONNX inputs and outputs: `images` and `orig_target_sizes` in; `char_codes`, `boxes` and `scores` out, top 24 (vertical) or 48 (horizontal).
   - That's why a student drops into meikiocr or Firefly with no code change. The detector is a new design; meikiocr and Firefly recognize it by its single 4-D output.
2. **A score to beat.** At the start of every recognizer run, the teacher is scored on the validation set through the same pipeline path. A student has to clearly beat it on the benchmark before it's accepted.
3. **Pseudo-labels for real footage.** This is the actual knowledge transfer, and it is what fixed the detector on game art (see [benchmark.md](benchmark.md#detectors-on-real-screenshots-and-game-footage)).
   - **Why it works:** the teacher is conservative. It rarely invents text on game art, which is exactly what the synthetic-only detector did. Everything outside its labels teaches the student "this isn't text".
   - **Its weakness, dense text:** read whole, a screen is shrunk to 960×544 and capped at 64 lines. So it also reads tiles at its own input size (`--tiles`). On a Wikipedia page that's 157 lines instead of 64.
   - **Two pipelines:** box labels need the student to agree on the box, so the teacher's mistakes stay out. Text labels, the only ones recognizer training uses, need both pipelines to read the same text. Uncertain regions are masked out of the loss, never taught as background.

## Why synthetic data does most of the work

On synthetic data the labels are exact, which makes them better than the teacher's own output. The teacher misses the first character of a vertical column about 20% of the time, and training on its predictions would copy that mistake; training on rendered text doesn't. That's how the vertical student reaches CER 0.029 against the teacher's 0.225 on the same validation set, with first-character misses down from 19.7% to 0.8%. On synth-v2, with the seg detector, vertical CER goes from 0.236 to 0.043.

## What makes the students drop-in

- **Cut like inference.** The training data is cut with the pipeline's own functions (`_plan_vertical_segments`, `_plan_horizontal_segments`, `_crop_interpolation`). Character boxes get random margins on each side, the way a detector would box them.
- **Validated inside the pipeline.** A recognizer student runs inside `MeikiOCR` in place of the ONNX session. The detector is scored with the pipeline's own sizing and box extraction (`_seg_input_size`, `_boxes_from_text_map`).
- **Result:** what a student is trained and scored on is exactly what it sees at inference.

## Status

The current state is kept in the [roadmap](roadmap.md) (Phase 3). In short:

- **Vertical recognizer:** `vrec-ft`, done; synth-v2 vertical CER 0.236 -> 0.010 (no real vertical text to check it on).
- **Horizontal recognizer:** `hrec-latin`, done; better than the teacher on the real screenshots with the seg detector (desktop page CER 0.204 -> 0.193, games 0.190 -> 0.185), worse with D-FINE boxes on games.
- **Detector:** `det-icons-ft` (synthetic, then game art, real footage, UI icons and game lettering, tight dialogue blocks, then rows of separate items with and without icons), with the band split and fragment merge. On the 20 hand-labelled real screenshots, with the students, it beats the upstream pipeline on desktop (page CER 0.179 against 0.290) and on games (0.167 against 0.180). It still misses big stylized logos and boxes some cartoon faces on busy title screens.

See [training.md](training.md) for the commands and numbers.
