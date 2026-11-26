# Training

Model training lives in `training/` and uses its own venv (`.venv-train`, see `training/requirements.txt`). It isn't shipped to PyPI. So far there's one model: the segmentation text detector in `training/det/`.

```bash
.venv-train/Scripts/python training/det/train.py --name run1 --iters 20000 --variant small
.venv-train/Scripts/python training/det/train.py --name run1 --iters 20000 --variant small --resume
.venv-train/Scripts/python training/watch.py run1          # browser dashboard (any venv; stdlib only)
```

`--resume` continues from `runs/<name>/last.pt`, which is saved every 1000 iterations. Ctrl+C stops a run cleanly.

## The segmentation detector

`training/det/` trains a DBNet-style detector to replace D-FINE's 960x544, 64-box detector:

- **Model** (`model.py`): an ImageNet-pretrained MobileNetV3 (`--variant small` or `large`), a light FPN (1x1 laterals summed top-down) and a depthwise-separable head. It outputs a text-kernel probability map at stride 2 (or 4). Input is BGR in [0, 1] at any size that's a multiple of 32; normalization is inside the graph. Small/stride 2 has 0.98 M parameters (a 3.9 MB ONNX file).
- **Targets** (`data.py`): each line box shrunk by `SEG_SHRINK` (0.2) of its thickness per side. A cell is positive when its centre lies in a kernel, and a kernel thinner than a cell still marks its centre cell, so 9 px text keeps a kernel. Boxes cut by a crop are masked out instead of being learned as background.
- **Data**: full synthetic screens rendered on the fly by `tools/synth/screens.py` (dialogue, menus, vertical blocks, labels, dense UI text, clutter; 35% of text is 9-12 px). The screen is scaled as the pipeline would scale it (long side 960/1280/1600, ±30%), then 640 px crops are taken, mostly near text. Validation is 200 fixed screens: `python tools/synth/screens.py --out bench/data/det-val --count 200 --seed 1000`.
- **Loss** (`loss.py`): BCE with 3:1 hard-negative mining, plus dice.
- **Export** (`export.py`): `python training/det/export.py training/runs/<name>/best.pt --out det-seg.onnx` writes ONNX with dynamic N/H/W and checks it against PyTorch at four sizes. Load it with `MeikiOCR(det_model="det-seg.onnx")` or `bench/evaluate.py --det-model det-seg.onnx`; meikiocr recognizes a detector with one 4-D output as a segmentation detector (see [architecture.md](architecture.md#segmentation-detector)).

First run, `small-s2-20k` (`--variant small --stride 2 --iters 20000`, batch 12, lr 2e-3, about 80 minutes on a GTX 1070):

| iter | precision | recall | F1 | recall 9-15 px | 16-23 px | 24+ px |
| --- | --- | --- | --- | --- | --- | --- |
| 2000 | 0.851 | 0.818 | 0.834 | 0.761 | 0.927 | 0.989 |
| 10000 | 0.916 | 0.917 | 0.916 | 0.893 | 0.959 | 0.996 |
| 20000 | 0.937 | 0.931 | 0.934 | 0.907 | 0.980 | 0.998 |

Val F1 was still rising slowly at the end, so a longer run may help. Its benchmark results against D-FINE are in [benchmark.md](benchmark.md#segmentation-detector).

## Watching a run

Runs last hours, so there are two live views. Both read the same files, and neither affects training.

### Terminal panel

When stdout is a terminal (and `rich` is installed), `train.py` shows a live panel instead of a stream of lines:

- progress bar, elapsed time and ETA (which counts the validation runs still to come)
- status (training / validating k/N), it/s (latest and average), data-wait, learning rate, share of text pixels in the batch
- loss, bce, dice and gradient norm, each with its latest value and a sparkline of up to the last 400 logging windows (20k iterations). The loss also gets its moving average and minimum. The gradient norm shows its window max and flags `(clipped)` above 5.
- GPU: utilisation, temperature, power (with `nvidia-ml-py`), and torch and device memory
- the last 8 validation runs, with arrows against the previous one and the best F1 starred
- warnings: a NaN/Inf loss, a loss spike (more than 3x the moving average) and each new best checkpoint

With `--no-live`, or when output is piped, it prints the old plain lines, with grad norm and ETA added.

### Browser dashboard

```bash
python training/watch.py                 # newest run
python training/watch.py run1 --port 8765 --no-open
```

`watch.py` serves a page on `127.0.0.1` that refreshes every 5 s. It can attach to a run that's already going, and it lists every run under `training/runs/`. Every label with a dotted underline explains itself when you hover over it or tab to it. It shows:

- cards: progress, time left, speed, loss, best and latest val F1, GPU memory/utilisation/temperature, model config
- charts (hover for values): training loss/bce/dice on a log scale with adjustable smoothing, val P/R/F1, recall by text size and orientation, precision by box thickness, learning rate, grad norm, text-pixel share, it/s, data-wait and GPU, with the best checkpoint marked. "Compare with" overlays another run as dashed lines.
- the validation table. Clicking a row shows its **error breakdown**: recall by size and orientation, precision by thickness, missed lines, false positives and the 5 worst val images.
- **prediction previews** for each validation: 4 fixed val screens (the most small-text, vertical, large-text and dense ones) plus the worst-scoring screen. Found lines are green, missed lines red, false positives orange, and the probability map is on the right. A slider steps through the validations to show how predictions develop.

Runs from before `metrics.jsonl` existed are read from their `log.txt`. Their losses, speed and val P/R/F1 by size show up, but they have no previews, GPU data or breakdown.

## Files in a run

`training/runs/<name>/` (git-ignored):

| File | Contents |
| --- | --- |
| `config.json` | the arguments and parameter count |
| `log.txt` | human-readable log, in the same format as always |
| `metrics.jsonl` | one JSON record per line: `start`, `train` (every 50 iters), `val`, `event`. On `--resume`, records past the checkpoint are dropped. |
| `previews/iter_<NNNNNN>_<k>_<image>.jpg` | prediction previews (`--previews N`, 0 disables) |
| `last.pt`, `best.pt` | latest checkpoint (with optimizer) and best val F1 weights |

The shared code is `training/monitor.py` (records, ETA, GPU stats, terminal panel) and `training/watch.py` + `training/dashboard.html`. The recognizer training should reuse them. The detector-specific breakdown and previews are in `training/det/diagnostics.py`.
