# meikiocr documentation

Reference documentation for `meikiocr`, a local OCR pipeline for Japanese video-game text. These docs are written for both human contributors and coding agents: they describe how the code actually behaves, including edge cases and known quirks, not just the happy path.

| Document | What it covers |
| --- | --- |
| [getting-started.md](getting-started.md) | Installing, GPU setup, first run |
| [cli.md](cli.md) | The `meikiocr` command, every flag, exit codes, output modes |
| [python-api.md](python-api.md) | `MeikiOCR` class: constructor and public methods |
| [output-format.md](output-format.md) | The exact shape of results returned by the API and `--json` |
| [architecture.md](architecture.md) | How the detection and recognition pipeline works, step by step |
| [models.md](models.md) | The ONNX models, their inputs and outputs, caching, hard limits |
| [development.md](development.md) | Repo layout, how to check changes, releasing, known quirks |
| [benchmark.md](benchmark.md) | Synthetic data generator, scorer, metrics, current baseline numbers |
| [training.md](training.md) | Training the models (detector, recognizer students, teacher pseudo-labels), and the live terminal panel and browser dashboard for runs |
| [distillation.md](distillation.md) | Diagram: how the teacher, synthetic data, pseudo-labels and students fit together |
| [roadmap.md](roadmap.md) | Planned work for this fork, phase by phase |

## One-paragraph summary

`meikiocr` runs two ONNX models with ONNX Runtime. A **detection** model finds up to 64 text-line boxes in an image. Each box is classified as horizontal or vertical by its aspect ratio, cropped, resized to a fixed strip and passed to a **recognition** model (a horizontal one at 960x32 or a vertical one at 32x480). The recognizer predicts individual characters with boxes and confidences. A 1D non-maximum suppression along the reading direction picks the best non-overlapping characters, which are then joined into the line's text. Everything runs locally; the models are downloaded once from Hugging Face and cached. Local model files can replace any of the three (`det_model=` / `rec_model=` / `vrec_model=`), including the fork's own trained segmentation detector, which reads the screen at up to 1600 px with no line limit (see [architecture.md](architecture.md#segmentation-detector) and [training.md](training.md)).

## Source map

| File | Role |
| --- | --- |
| `meikiocr/ocr.py` | The whole pipeline: model loading, the `MeikiOCR` class, pre/postprocessing |
| `meikiocr/cli.py` | `meikiocr` console script (argparse wrapper around `MeikiOCR.run_ocr`) |
| `meikiocr/__init__.py` | Exports `MeikiOCR` and `__version__` |
| `demo.py` | Example script: OCRs a sample image from Hugging Face and saves a visualization |
| `tests/` | pytest suite: model-free unit tests, plus `-m slow` end-to-end tests |
| `bench/` | Benchmark scorer (`evaluate.py`, `metrics.py`), detector-only scoring (`det_eval.py`), side-by-side readings of unlabelled screenshots (`compare_real.py`), committed reports (`results/`) |
| `tools/synth/` | Synthetic data: benchmark samples (`generate.py`), full screens for detector training (`screens.py`), game-art backgrounds (`art.py`), UI icons and game lettering (`game_ui.py`) |
| `tools/label/`, `tools/capture/`, `tools/quantize/` | Label pre-filling for real screenshots, frame collection from the screen or videos, quantized model variants |
| `training/` | Model training (own venv, not shipped): `det/` detector, `rec/` recognizer students, `pseudo_label.py`, run monitor and dashboard |
| `pyproject.toml` | Packaging metadata, dependencies, console-script entry point |
