# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`meikiocr` is a small Python package (published to PyPI) for local OCR of Japanese video-game text. It wraps two ONNX models hosted on Hugging Face: a text-line detector and a character recognizer (with separate horizontal and vertical recognition models). Nearly all logic lives in `meikiocr/ocr.py`; `meikiocr/cli.py` is a thin argparse wrapper exposed as the `meikiocr` console script.

Full reference docs are in `docs/`: CLI, Python API, output schema, a detailed pipeline walkthrough, models and limits, development/known quirks (`docs/development.md`), the benchmark (`docs/benchmark.md`), model training and its live display (`docs/training.md`) and the fork's planned work (`docs/roadmap.md`). If a change affects behavior described there, update those docs in the same change, and tick off roadmap items when they're done.

`meikiocr/` is the shipped package and must stay lightweight (numpy, opencv, onnxruntime, huggingface-hub). Tests, benchmark, data tools and future training code go in `tests/`, `bench/`, `tools/` and `training/`.

## Commands

```bash
pip install -e . -r requirements-dev.txt   # editable install + pytest/pillow
pytest                                # fast model-free unit tests
pytest -m slow                        # end-to-end tests with the real models
python tools/synth/generate.py --out bench/data/synth --count 200 --seed 0   # benchmark data (git-ignored)
python bench/evaluate.py --data bench/data/synth --provider CPUExecutionProvider --compare bench/results/baseline.json
python demo.py                        # downloads a sample image, runs OCR, writes demo_result.jpg
meikiocr image.png                    # plain text output
meikiocr image.png --json             # full results: per-char bbox/conf + is_vertical
meikiocr image.png -o vis.jpg         # draw character boxes
```

**Every behavior change must report the benchmark `--compare` table. A pure refactor must produce byte-identical `--dump-predictions` output.** See `docs/benchmark.md`. On Windows, set `PYTHONIOENCODING=utf-8` when printing Japanese to the console. There's no linter or CI.

The first run downloads the models via `huggingface_hub`. Later runs load them from the local HF cache first (`local_files_only=True`) and only fall back to the network if that fails.

For GPU, swap `onnxruntime` for `onnxruntime-gpu`. `MeikiOCR` uses CUDA automatically when it's available.

**Releasing:** the version string lives in two places, `pyproject.toml` and `meikiocr/__init__.py`. Update both.

## Pipeline architecture (`meikiocr/ocr.py`)

Pure pre/postprocessing logic lives in module-level `_`-prefixed functions so it can be unit-tested without models. Keep new logic in that style.

The public API is `MeikiOCR.run_ocr`, `run_detection`, and `run_recognition`. Each follows a preprocess → inference → postprocess pattern built from `_`-prefixed methods.

1. **Detection:** the image is letterboxed (top-left aligned, zero-padded) into 960x544. The model also takes the original target size, so it returns boxes in original-image coordinates. Boxes below the threshold are dropped, then the rest are clamped, a box lying >80% inside a larger one of similar thickness is dropped as a duplicate (`_suppress_contained_boxes`), and the rest are put in reading order (`_reading_order`: rows top-to-bottom, blocks of vertical columns right-to-left). The model returns at most 64 boxes. A `det_model` with one 4-D output is a trained segmentation detector (`det_kind == 'seg'`, `_run_seg_detection`): the screen is scaled to a long side of at most 1600 (a smaller one is enlarged to 960), and boxes come from connected components of its text-kernel map (`_boxes_from_text_map`, `_unshrink`), with no box limit. A component spanning several touching rows is cut at the probability valleys between them (`_split_bands`), pieces of one broken line are rejoined (`_merge_row_fragments`), and its default threshold is 0.7, not 0.5 (`SEG_CONF_THRESHOLD`). Its vertical boxes are cropped narrower and further left for recognition (`VREC_SEG_CROP`), unless the vertical model's ONNX metadata `meikiocr.vrec_seg_crop` says otherwise (trained students say `0,0`).
2. **Orientation split:** in `run_ocr`, a box with `h > w` is treated as vertical. Horizontal and vertical boxes go through `_process_recognition_pipeline` separately, with different sessions and input shapes. Results stay index-aligned with the detection boxes (`results[i]` matches `text_boxes[i]`).
3. **Recognition preprocessing:**
   - Horizontal: a line wider than 40 line-heights is cut into pieces overlapping by half a line-height (`_plan_horizontal_segments`, `HREC_MAX_CHARS`, `HREC_OVERLAP`). Each piece is resized to height 32 and right-padded to 960. If it would be wider than 960, it is scaled down further. `effective_w`/`effective_h` record the real content area.
   - Vertical: the crop is resized to width 32 and bottom-padded to 480. A column taller than 320 after scaling is split into overlapping segments of 320 (`_plan_vertical_segments`, `VREC_MAX_CONTENT_HEIGHT`=320, `VREC_OVERLAP_PX`=64); the vertical recognizer reads short inputs much better than full 480 ones. The segments share the same original box index in `valid_indices`, so `crop_metadata` has one entry per segment, not one per box.
   - Crops are enlarged with bicubic interpolation (`_crop_interpolation`), shrunk with bilinear.
   - Batches are chunked by `max_batch_size` to cap memory use.
4. **Recognition postprocessing:** every character box is mapped back (`_map_char_box`) to global image coordinates using `crop_metadata`. Predictions that land in the padding are discarded. Candidates from all segments of a box are pooled, and a 1D NMS (`_nms_1d`) runs along the reading axis (x for horizontal, y for vertical): candidates are sorted by confidence and dropped if they overlap an accepted one by more than 30% of the shorter interval. This NMS is also what deduplicates characters in the overlap between vertical segments. `punct_conf_factor` scales down punctuation confidence before NMS. Survivors are sorted along the reading axis.
5. **`SWAPPED_PAIRS` fix-up:** the model consistently reverses certain two-kanji words. These are corrected with a lookup table that swaps both the text and the `chars` entries.

The output per line is `{'text', 'chars': [{'char', 'bbox', 'conf'}], 'is_vertical'}`. The CLI's `--json` output and downstream callers depend on this shape.

ONNX sessions disable intra/inter-op thread spinning on purpose, to keep CPU usage down when idle.
