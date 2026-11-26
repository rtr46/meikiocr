# How the distillation workflow is set up

The **teacher** is the upstream meikiocr models: the D-FINE detector and the two recognizers (3.2-4.6 M parameters each). The **students** are the smaller models trained in `training/` on the local GTX 1070.

The teacher's role is narrower than "distillation" usually suggests. The students learn mostly from **synthetic data with exact labels**, not from the teacher's outputs. The teacher supplies three things: the vocabulary and output format, a score to beat, and labels for real screenshots once there are any.

## Diagram

```
                     ┌───────────────────────────────────────────┐
                     │  TEACHER: upstream meikiocr models         │
                     │  D-FINE detector + 2 recognizers (3-4.6 M) │
                     └──┬──────────────────┬───────────────────┬──┘
                        │                  │                   │
        (1) vocabulary  │  (2) score to    │   (3) pseudo-labels on
        + output format │      beat        │       real screenshots
                        ▼                  │                   ▼
 ┌──────────────────────────┐              │   ┌──────────────────────────────┐
 │ SYNTHETIC DATA           │              │   │ training/pseudo_label.py     │
 │ (exact labels)           │              │   │  unlabeled game screenshots  │
 │                          │              │   │  → the teacher reads them    │
 │ tools/synth/screens.py   │              │   │  → keep a line if confident  │
 │  full screens for the    │              │   │    (mean ≥ 0.7, none < 0.4)  │
 │  detector                │              │   │  → optional: a 2nd pipeline  │
 │ training/rec/data.py     │              │   │    must read the same text   │
 │  single lines, cut with  │              │   │  → everything else becomes   │
 │  the pipeline's own code │              │   │    an "ignore" region        │
 └────────────┬─────────────┘              │   └──────────────┬───────────────┘
              │ 70-100% of training        │                  │ --pseudo-dir
              │                            │                  │ --pseudo-ratio 0.3
              ▼                            │                  ▼
 ┌──────────────────────────────────────┐  │   (built and tested, but idle:
 │ STUDENTS (GTX 1070)                  │◄─┼──  no real screenshots yet)
 │  det/  segmentation detector  0.98 M │  │
 │  rec/  vertical recognizer    1.84 M │  │
 │  rec/  horizontal recognizer  1.84 M │  │
 └────────────┬─────────────────────────┘  │
              │ every 5000 iterations      │
              ▼                            ▼
 ┌─────────────────────────────────────────────────────┐
 │ VALIDATION through meikiocr's real code path        │
 │  the student stands in for the ONNX session, so     │
 │  cutting, segments and NMS are exactly inference's. │
 │  The teacher is scored on the same boxes first.     │
 │  e.g. vertical: teacher CER 0.225, student 0.046    │
 └────────────┬────────────────────────────────────────┘
              │ best.pt
              ▼
 ┌──────────────────────────────┐     ┌──────────────────────────────────────┐
 │ export.py → ONNX             │────►│ DROP-IN REPLACEMENT                  │
 │  same contract as the        │     │  meikiocr: MeikiOCR(vrec_model=...)  │
 │  teacher, PyTorch parity     │     │  Hotaru:   models/meiki/*.onnx       │
 │  check, metadata             │     │  scored with bench/evaluate.py       │
 │  (vertical crop "0,0")       │     │  --compare against the teacher       │
 └──────────────────────────────┘     └──────────────────────────────────────┘
```

## What the teacher supplies

1. **Vocabulary and output format.**
   - `training/rec/vocab.py` reads the teacher's `char_code_lut` (4372 code points), and the students use the same class list.
   - They also keep the same ONNX inputs and outputs: `images` and `orig_target_sizes` in; `char_codes`, `boxes` and `scores` out, top 24 (vertical) or 48 (horizontal).
   - That's why a student drops into meikiocr or Hotaru with no code change.
2. **A score to beat.** At the start of every recognizer run, the teacher is scored on the validation set through the same pipeline path. A student has to clearly beat it on the benchmark before it's accepted.
3. **Pseudo-labels for real images.** This is the actual knowledge-transfer part. It's built, but nothing has used it yet.
   - Synthetic screens can't show the students real game art. When screenshots are dropped in a folder, the teacher labels the lines it's sure of; with `--agree-*`, two pipelines must agree.
   - Uncertain regions are masked out of the loss, so a student never learns "this real text is background".
   - Both trainers mix these screens in, about 30% of the time by default.

## Why synthetic data does most of the work

On synthetic data the labels are exact, which makes them better than the teacher's own output. The teacher misses the first character of a vertical column about 20% of the time, and training on its predictions would copy that mistake; training on rendered text doesn't. That's how the vertical student reaches CER 0.046 against the teacher's 0.225 on the same validation set, with first-character misses down from 19.7% to 3.3%.

## What makes the students drop-in

- **Cut like inference.** The training data is cut with the pipeline's own functions (`_plan_vertical_segments`, `_plan_horizontal_segments`, `_crop_interpolation`). Character boxes get random margins on each side, the way a detector would box them.
- **Validated inside the pipeline.** The student runs inside `MeikiOCR` in place of the ONNX session.
- **Result:** what a student is trained and scored on is exactly what it sees at inference.

## Status

- **Vertical recognizer:** training (60k iterations).
- **Horizontal recognizer:** next.
- **Detector:** a longer 60k run, paused at 7000 iterations; it resumes after the recognizers.
- **Pseudo-labels:** waiting for real screenshots. A few dozen to a few hundred from games you play would activate them, and would also give the real-screenshot check needed before any of this becomes the default.

See [training.md](training.md) for the commands and [benchmark.md](benchmark.md#segmentation-detector) for the measured results.
