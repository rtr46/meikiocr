# Development

## Repository layout

```
meikiocr/              the shipped package (keep dependencies light)
  __init__.py          exports MeikiOCR, __version__
  ocr.py               the whole pipeline (see architecture.md)
  cli.py               `meikiocr` console script
tests/                 pytest suite (not shipped)
bench/                 benchmark scorer + committed result reports (not shipped)
  evaluate.py, metrics.py, results/*.json, data/ (git-ignored)
tools/synth/           synthetic ground-truth data generator (not shipped)
demo.py                end-to-end example on a sample image
pyproject.toml         packaging, dependencies, entry point, pytest config
requirements-dev.txt   dev-only deps (pytest, pillow)
docs/                  this documentation
CLAUDE.md              short guide for Claude Code
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    POSIX: source .venv/bin/activate
pip install -e . -r requirements-dev.txt
```

## Checking changes

There is no linter configuration or CI. There are three levels of checks:

```bash
pytest                    # fast, model-free unit tests (< 1 s)
pytest -m slow            # loads the real models; end-to-end schema/orientation checks
python bench/evaluate.py --data bench/data/synth --compare bench/results/baseline.json
```

The benchmark is described in [benchmark.md](benchmark.md). Any change to pipeline behavior should report its `--compare` table, and a pure refactor should show byte-identical `--dump-predictions` output.

Pure pipeline logic lives in module-level `_`-prefixed functions in `ocr.py` (`_nms_1d`, `_map_char_box`, `_plan_vertical_segments`, `_fix_swapped_pairs`) so it can be unit-tested without models. Put new postprocessing logic in the same style. When fixing a known quirk that a test pins down (look for "known quirk" comments in `tests/`), update that test.

Manual checks are still useful, especially for coordinates:

```bash
python demo.py                          # sample image → printed text + demo_result.jpg
meikiocr some_image.png --json          # check the structure and coordinates
meikiocr some_image.png -o vis.jpg      # check that character boxes line up with the text
```

Suggestions for a useful check:

- Compare `--json` output before and after the change on a few fixed images: a horizontal dialogue box, a screen with vertical text (including a column tall enough to be split into segments), and a screen with many lines.
- When changing anything about coordinates, open the `-o` visualization. Boxes in the wrong place are much easier to spot there than in the JSON.
- `logging.basicConfig(level=logging.DEBUG)` shows every candidate character kept or suppressed by NMS, and every vertical segment.
- Try both `CPUExecutionProvider` and `CUDAExecutionProvider` if your change touches session setup.

## Releasing

1. Bump the version in **both** `pyproject.toml` (`version = ...`) and `meikiocr/__init__.py` (`__version__ = ...`). They are not synced automatically, and the CLI's `--version` reads `__init__.py`.
2. Build and upload:
   ```bash
   pip install build twine
   python -m build
   twine upload dist/*
   ```

## Code conventions seen in the repo

- Each source file starts with a `# ./path/to/file.py` comment.
- Public methods (`run_ocr`, `run_detection`, `run_recognition`) have Google-style docstrings; internal helpers are `_`-prefixed and undocumented.
- Configuration lives in module-level `UPPER_CASE` constants at the top of `ocr.py`, not in constructor arguments.
- Logging goes through the module logger (`logger.debug`/`info`/`warning`), never `print`, in library code. The CLI writes results to stdout and errors to stderr.
- The library returns plain dicts and lists so results can be serialized to JSON directly.

## Known quirks and sharp edges

Discovered by reading the code. Useful when debugging or deciding what to fix.

- **README API examples are wrong.** They pass `self` and use `det_threshold`/`rec_threshold` on `run_detection`. The real call is `ocr.run_detection(image, conf_threshold=0.5)`.
- **`run_detection` has no confidence values** in its result, even though its docstring says it has.
- **Over-wide horizontal lines have slightly wrong y coordinates.** When a line is scaled down to fit within 960 pixels, its content height drops below 32, but character y coordinates are still scaled by `crop_h / 32` instead of `crop_h / effective_h`.
- **`SWAPPED_PAIRS` fixes only the first occurrence** of each pair per line.
- **The provider fallback is silent.** An unavailable `provider` argument is ignored without a warning; check `active_provider`.
- **The ONNX Runtime log level is changed for the whole process** by `set_default_logger_severity(3)` in the constructor.
- **Line order is by top edge only**, so vertical text doesn't come out in right-to-left column order.
- **Detector emits horizontal boxes across tightly packed vertical columns.** When vertical columns are close together, the detector often also returns a short horizontal box spanning the top character of each column. That box is recognized as a horizontal line of nonsense (one char per column), and the columns themselves tend to lose their first character. This is the largest source of vertical CER in the benchmark baseline. Found by the synthetic benchmark.
- **Non-BGR inputs are not handled.** Grayscale or 4-channel images will fail or give wrong results; convert to 3-channel BGR first.
