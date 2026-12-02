# Roadmap

This fork is the lab for Firefly Reader ("Firefly", the user's app, which has its own TypeScript port in `src/server/ocr/meiki.ts`): work lands there as drop-in ONNX models or as measured ideas ported to `meiki.ts`, scored with `bench/evaluate.py --hotaru`. Planned work, in order. Each item should be a small, separately reviewable change with before/after numbers from the [benchmark](benchmark.md). Agents: pick the first unchecked item in the earliest unfinished phase, unless told otherwise.

Layout rule: `meikiocr/` stays a lightweight inference package (numpy, opencv, onnxruntime, huggingface-hub). Tests, benchmark, data tools and training code live in `tests/`, `bench/`, `tools/` and `training/`, which aren't shipped to PyPI.

## Phase 1: Foundations

- [x] Extract pure helpers from `ocr.py` (`_nms_1d`, `_map_char_box`, `_plan_vertical_segments`, `_fix_swapped_pairs`) and unit-test them (`tests/`)
- [x] Synthetic data generator (`tools/synth/`)
- [x] Scorer with detection P/R, CER, page CER, latency (`bench/evaluate.py`), plus a committed baseline
- [x] Labeling helper that pre-fills ground-truth JSON from `run_ocr` output for hand correction (`tools/label/prefill.py`)
- [ ] Real-screenshot set in `bench/data/real/`, 50-100 images including vertical text (needs screenshots from the user). So far 20 are hand-labelled, `bench/data/real-game` (15) and `real-desktop` (5), with only one vertical line (see [benchmark.md](benchmark.md#hand-labelled-real-screenshots)); vertical game text and more desktop pages are missing
- [x] Score a running Firefly (`--hotaru`, `--gray`) and record its baselines
- [ ] Record a CUDA baseline (`pip install onnxruntime-gpu`)

## Phase 2: Pipeline refinement (no training)

**Known quirks** (see [development.md](development.md#known-quirks-and-sharp-edges)):
- [x] Over-wide horizontal lines: scale y by `effective_h`, not `INPUT_REC_HEIGHT` (`_map_char_box`)
- [x] `SWAPPED_PAIRS`: fix every occurrence, not just the first
- [x] Warn when the requested provider is unavailable
- [x] Accept grayscale and BGRA images
- [x] `run_detection`: include `conf`

**Vertical text:**
- [x] In Firefly: vertical recognizer, near-square boxes follow their neighbors, columns read right-to-left (Firefly branch `feat/meiki-vertical`; vertical CER 1.48 → 0.25, page CER 0.68 → 0.12)
- [x] Duplicate detection boxes (the same column twice): suppress them here (`_suppress_contained_boxes`; det precision +0.005 on both sets)
- [x] Port duplicate-box suppression to Firefly (branch `fix/meiki-duplicate-lines`; synth-v2 page CER 0.179 → 0.160)
- [x] Vertical recognizer drops the first character of a column: tried extra top padding and top context, none helps on synth-v2 (see [benchmark.md](benchmark.md)), so it's left to Phase 3
- [ ] Spurious horizontal boxes across tightly packed column tops: not seen on the current set; revisit if real screenshots show it
- [x] Port right-to-left column order to the Python package (`_reading_order`; page CER 0.240 → 0.097 on synth, 0.274 → 0.182 on synth-v2)
- [x] Retune `VREC_MAX_CONTENT_HEIGHT` / `VREC_OVERLAP_PX` on the benchmark (split from 320 into segments of 320: vertical CER 0.430 → 0.371 on synth-v2; overlap doesn't matter)
- [x] Port the 320 segment height to Firefly (branch `feat/meiki-vertical-segments`; synth-v2 vertical CER 0.387 → 0.327)
- [x] Optional `blocks` output, additive to the existing per-line schema (`group_blocks(results)`)

**Long horizontal lines:**
- [x] Split lines beyond the ~48-char recognizer limit into overlapping segments, as vertical columns already are (`_plan_horizontal_segments`; long-line set CER 0.445 → 0.076)

**Pop-up dictionary use** (new additive API, also exposed in the CLI):
- [x] `region=(x1, y1, x2, y2)` on `run_ocr`: crop before detection, so small text is detected at a higher effective resolution
- [x] `ocr_at_point(image, x, y)`: returns the line and character index under a cursor
- [x] Frame cache: skip detection when the frame is unchanged, and re-recognize only changed boxes (`FrameCache`; identical frame ~2 ms instead of ~188, a changed frame saves little)
- [x] Optional warm-up at construction (`warmup=True` / `warmup()`)

**Cheap speedups:**
- [x] FP16 / INT8 (`onnxruntime.quantization`) variants on the CPU, benchmarked (`tools/quantize/`): none accepted, see [benchmark.md](benchmark.md#quantized-models-cpu)
- [ ] TensorRT EP and FP16 on a GPU with fast float16 (needs `onnxruntime-gpu`; the GTX 1070 has slow float16)

## Phase 3: Distillation / model replacement (GPU)

- [x] Inspect the ONNX graphs to confirm the architecture: D-FINE-style, 3.2-4.6 M parameters each (see [models.md](models.md#architecture))
- [x] Constructor option to load local model files (to test experimental models without uploading): `det_model` / `rec_model` / `vrec_model`, and `--det-model` / `--rec-model` / `--vrec-model` in `bench/evaluate.py`
- [x] Teacher pseudo-labels: `training/pseudo_label.py` (confidence filter, optional agreement of two pipelines, ignore regions) and `--pseudo-dir` in both trainers (see [training.md](training.md#teacher-pseudo-labels-real-screenshots))
- [x] Pseudo-label real game footage and fine-tune on it: ~1130 frames from four videos (`tools/capture/collect.py`), Steins;Gate held out. The first detector boxed game art as text (451 false lines on a PC-98 screenshot); after the art-background and real-footage fine-tunes (`det-art-ft`, `det-real-ft`), 6. Held-out Steins;Gate: false boxes 2.81 -> 0.14 per frame, F1 0.31 -> 0.78
- [x] Detector: UI icons boxed as text. Icon rows and game lettering in the synthetic screens (`--icon-ratio`, `--styled-ratio`, `det-ui-ft`), then threshold 0.7: det-val-ui false boxes 4.75 -> 0.40 per screen, F1 0.810 -> 0.949. Still weak: large stylized logos, cartoon faces on busy title screens, UI buttons cut off at the screen edge, furigana merged with its line
- [x] Dense dialogue rows merged into one box (real games: line CER 0.544 against D-FINE's 0.180). Tight-block fine-tune (`--tight-ratio`, `det-tight-ft`), band split, fragment merge and seg threshold 0.7 (`_split_bands`, `_merge_row_fragments`, `SEG_CONF_THRESHOLD`): real games line CER 0.210, page CER 0.189 against D-FINE's 0.180 / 0.180; real desktop page CER 0.204 against 0.290 (see [benchmark.md](benchmark.md#hand-labelled-real-screenshots)). Ported to Firefly (`splitBands`, `mergeRowFragments`; identical boxes on 50 maps)
- [x] Training setup on the local GTX 1070 (`training/`, `.venv-train`), synthetic full screens (`tools/synth/screens.py`) and a live run display (see [training.md](training.md))
- [x] First detector: a 0.98 M-parameter segmentation detector (MobileNetV3-Small) with no box limit, read at up to 1600 px. On synth-v2: line CER 0.183 -> 0.094, small-text detection recall 0.875 -> 0.994 (see [benchmark.md](benchmark.md#segmentation-detector))
- [x] Firefly: bicubic line pieces and the seg-detector path (`linesFromTextMap`, picked by the model's outputs), branches `feat/meiki-bicubic-pieces` and `feat/meiki-seg-detector` (synth-v2 line CER 0.167 -> 0.100)
- [ ] Firefly's D-FINE path reads the real game screenshots much better than this package's (page CER 0.141 against 0.180, detection recall 0.967 against 0.902; [benchmark.md](benchmark.md#hand-labelled-real-screenshots)). Find which of its differences does it (stretching near-16:9 screens, threshold 0.4, its line layout, pieces of 40 characters) and port it back
- [ ] Detector: separate items on one row joined into one box (buttons, a name beside its line). `--spaced-ratio` rounds: `det-spaced-ft` (gaps from 1.5 text sizes) also splits ordinary lines at a full-width space; `det-spaced2-ft` (gaps from 2) splits a name from its line and is the best on desktop (Firefly page CER 0.193 -> 0.186) but worse on games (0.184 -> 0.200). Button bars stay joined through the icon beside each label. `det-icons-ft` (`--spaced-icons`) is better on both real sets (Firefly page CER: games 0.184 -> 0.180, desktop 0.193 -> 0.179) and is in the package, but the AUTO / SKIP / LOG bar is still one box: the icons fire as characters
- [ ] Firefly reads a Skyrim crafting menu much worse than meikiocr with the same seg models (25 wrong characters against 14: short items missing, numbers lost); find the difference
- [x] Make it the default: `det-icons-ft` (best.pt, iter 6000) with `hrec-latin` and `vrec-ft`, packaged by `training/package.py`, now Firefly's Desktop pages models (`models/meiki-desktop/`, Settings > Text reader > Models; branch `feat/meiki-seg-detector`), LGPL-3.0 like the upstream models. Games keep rtr46's models (`models/meiki/`, the default), which read game fonts better. Against rtr46's models: 19.1 MB against 46.0, desktop page CER 0.281 -> 0.179 and games 0.141 -> 0.180 in Firefly, faster on CPU and GPU ([benchmark.md](benchmark.md#upstream-against-the-new-models)). The plain longer run (`small-s2-60k`) is retired: more iterations on the same data wouldn't fix game art
- [ ] Firefly's GPU memory with the new models: 1.90 GB against 1.26 GB with rtr46's (vertical text on, after 20 real screenshots); the recognizers add the most. Find out why (activation size at batch 32, per-shape buffers) and bring it down
- [x] Held-out game set (`bench/data/real-heldout`, [benchmark.md](benchmark.md#held-out-game-frames)): 55 hand-checked frames from Final Fantasy Resonance, Zelda: Ocarina of Time (remake) and Steins;Gate. Page CER: rtr46's models 0.131, the new package 0.264. The yardstick for game training
- [ ] Horizontal student on a held-out game's font: on Steins;Gate (150 frames, never trained on) its text differs from the teacher's near-perfect reads in 0.305 of characters (に -> I, と -> ど), and the 15 labelled game screens don't catch it. Hand-label held-out frames, then widen the fonts and real crops it trains on
- [ ] Cartoon title screens: the new detector boxes cartoon characters and breaks buttons into pieces (one screen, page CER 0.51 -> 0.97)
- [x] Recognizer student training (`training/rec/`): same ONNX contract and vocabulary as the teacher, 1.84 M parameters
- [x] Vertical recognizer student (`vrec-60k`): synth-v2 vertical CER 0.236 -> 0.043 with the seg detector, first character of a column missed 19.7% -> 0.8% on its val set, ~10 ms faster per read (see [benchmark.md](benchmark.md#vertical-recognizer-student))
- [x] Vertical student fine-tuned on the fixed data (`vrec-ft`): synth-v2 vertical CER 0.045 -> 0.010 (no real vertical text to check it on yet)
- [x] Horizontal recognizer student: `hrec-ft` (data fixed) beat the teacher on every synthetic set but couldn't read Latin script on real screenshots (desktop horizontal CER 0.198 -> 0.377). With Latin lines (`--latin-ratio`, `hrec-latin`): synth-v2 horizontal CER 0.024 -> 0.003, real desktop 0.198 -> 0.184, real games level (0.146 / 0.147); page CER 0.204 -> 0.193 and 0.190 -> 0.185 with the seg detector. 7.7 MB against 18.6 MB, in the package
- [ ] Horizontal student's weak spots: voicing marks (ボ/ポ, こ/ご), large game text (24+ px), dot runs, tiny menu text; with Firefly's D-FINE boxes it loses on games (page CER 0.141 -> 0.153)
- [ ] Export with the identical ONNX I/O contract. Accept it only if CER stays within an agreed tolerance and it's measurably faster or better on vertical text

- [ ] Voicing marks in small, chunky menu fonts: on the Sims' Create-a-Sim screen (`real-game/026`) every reader of ours reads ボ as ポ, ペ as ベ and ジ as シ (rtr46's reader doesn't). Synthetic lines heavy on dakuten / handakuten pairs at 10-16 px may fix it
- [ ] Run C's detector sometimes widens a line's box over the icon beside it (the ◀ arrow before ペンキ on the same screen, the ZR button in Zelda), which reads as an extra character. Detector E fixes Zelda's, but cuts ellipses off
- [ ] Icon junk without retraining: a pipeline rule that drops lines read as only dots, zeros or symbols with low confidence (Zelda's hearts), tuned on frames outside the benchmark
- [ ] Stylized Latin UI labels ("AUTO", "YOU GOT TIPS"): run C misses them and R4 misreads them; they're 9.4% of Steins;Gate's labelled characters. Decide whether the benchmark should also report a Japanese-only page CER
- [ ] More real footage beyond the six training videos: round 9 showed more frames of the same videos don't move the reader
- [x] A real desktop benchmark: `real-desktop2`, 23 pages of the user's own desktop (651 lines), hand-corrected three-reader drafts
- [x] Desktop symbols: Wikipedia citation marks (`[58]`) were most of the reader's symbol errors in Japanese desktop lines. Round 10 (`--cite-ratio`, `hrec-r7`): bracket errors 82 -> 12, desktop page CER 0.117 -> 0.110 (Firefly 0.116 -> 0.110), the other real sets hold
- [x] Ship `hrec-r7` in Firefly's Desktop pages set (everyday desktop 0.116 -> 0.110 there, the other sets hold)
- [ ] A models release with `hrec-r7` (packaged in `training/release/2026-11-28-r7`; publishing is the user's call)
- [ ] Desktop Latin text: Latin-only lines are 18.5% wrong against 6.7% for Japanese lines; narrow letters (i, l, r, t) in small proportional fonts get dropped
- [ ] Browser-rendered desktop training pages with exact labels (needs Playwright as a dev-only dependency: ask first)

## Comparisons and docs

- [x] Rewrite the README from scratch: it's now the trust me bro benchmarks of the latest models against rtr46's (accuracy on four real sets, speed, size, ten screenshots with the text each side read), where to get the models and their checkpoints, what was trained, and a short usage section
