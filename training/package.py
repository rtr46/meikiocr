# ./training/package.py
"""
Collect trained models into a release folder that drops into Hotaru (models/meiki-desktop/) and works with meikiocr.

    python training/package.py --out training/release/2026-11-28 --checkpoints \
        --det training/runs/det-auth-tbj-ft/det-seg-best.onnx --rec training/runs/hrec-r4/rec.onnx \
        --vrec training/runs/vrec-ft/vrec.onnx

Each given model is copied under Hotaru's file name (detect.onnx, recognize.onnx,
recognize-vertical.onnx); a slot that isn't given keeps the upstream model and gets no file. A vertical
model whose ONNX metadata sets meikiocr.vrec_seg_crop (the students from training/rec/) also gets
recognize-vertical.json, the sidecar Hotaru reads instead (it can't read ONNX metadata). MODELS.md lists
each file's source, size, parameter count and SHA-256, and how to use the folder.

With --checkpoints, each model that came from a training run (training/runs/<name>/...) also gets that run's best.pt and
config.json in checkpoints/<name>.pt and <name>.config.json, to continue training from (--init). Paths in them are made
relative to the repository, and anything else under the user's home folder becomes "~", so a release published from
this folder doesn't carry local paths. The .pt files need torch (.venv-train).
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"det": "detect.onnx", "rec": "recognize.onnx", "vrec": "recognize-vertical.onnx"}
ROLES = {"det": "detector", "rec": "horizontal recognizer", "vrec": "vertical recognizer"}


def describe(path):
    import onnx
    m = onnx.load(str(path))
    params = sum(int(__import__("numpy").prod(t.dims)) for t in m.graph.initializer)
    meta = {p.key: p.value for p in m.metadata_props}
    return params, meta


def scrub(value, root=ROOT, home=Path.home()):
    """`value` (nested dicts, lists, strings) with absolute local paths removed: the repository's own prefix dropped
    (paths become relative to it), and the home folder replaced by "~"."""
    if isinstance(value, dict):
        return {k: scrub(v, root, home) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrub(v, root, home) for v in value)
    if isinstance(value, str):
        for base in (str(root), root.as_posix()):
            for sep in ("\\", "/"):
                value = value.replace(base + sep, "")
            value = value.replace(base, ".")
        for base in (str(home), home.as_posix()):
            value = value.replace(base, "~")
    return value


def run_dir(model_path):
    """The training run a model file came from (training/runs/<name>/...), or None."""
    parts = Path(model_path).resolve().parts
    for i in range(len(parts) - 2):
        if parts[i] == "training" and parts[i + 1] == "runs":
            return Path(*parts[:i + 3])
    return None


def copy_checkpoint(run, out):
    """Copies run's best.pt and config.json into out/checkpoints/, scrubbed. Returns the checkpoint's file name."""
    import torch
    dst = out / "checkpoints"
    dst.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    torch.save({k: (v if k in ("model", "opt") else scrub(v)) for k, v in ck.items()}, dst / f"{run.name}.pt")
    if (run / "config.json").exists():
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        (dst / f"{run.name}.config.json").write_text(json.dumps(scrub(cfg), indent=1) + "\n", encoding="utf-8")
    return f"{run.name}.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--det", type=Path); ap.add_argument("--rec", type=Path); ap.add_argument("--vrec", type=Path)
    ap.add_argument("--note", default="", help="a line for MODELS.md (e.g. how they were chosen)")
    ap.add_argument("--checkpoints", action="store_true", help="also copy each model's run best.pt and config.json")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows, kw, ckpts = [], [], []
    for slot in ("det", "rec", "vrec"):
        src = getattr(args, slot)
        if src is None:
            rows.append(f"| {ROLES[slot]} | upstream (not replaced) | | | |")
            continue
        dst = args.out / NAMES[slot]
        shutil.copyfile(src, dst)
        params, meta = describe(dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        rows.append(f"| {ROLES[slot]} | `{NAMES[slot]}` from `{scrub(src.resolve().as_posix())}` | "
                    f"{dst.stat().st_size / 1e6:.1f} MB | {params / 1e6:.2f} M | `{sha[:16]}` |")
        kw.append(f'{slot}_model="{args.out.name}/{NAMES[slot]}"')
        if slot == "vrec" and "meikiocr.vrec_seg_crop" in meta:
            x1, x2 = (float(v) for v in meta["meikiocr.vrec_seg_crop"].split(","))
            (args.out / "recognize-vertical.json").write_text(f'{{"segCrop": [{x1:g}, {x2:g}]}}\n', encoding="utf-8")
        run = run_dir(src) if args.checkpoints else None
        if run is not None and (run / "best.pt").exists():
            ckpts.append(f"| {ROLES[slot]} | `checkpoints/{copy_checkpoint(run, args.out)}` (and `.config.json`) |")
    flags = " ".join(f"--{slot}-model {args.out.name}/{NAMES[slot]}" for slot in ("det", "rec", "vrec") if getattr(args, slot))
    ckpt_text = ""
    if ckpts:
        ckpt_text = f"""
## Checkpoints

Each model's training checkpoint (its run's best.pt, PyTorch) and the run's settings, to continue training from:
`training/det/train.py --init` (detector) or `training/rec/train.py --init` (recognizers).

| Role | Checkpoint |
| --- | --- |
{chr(10).join(ckpts)}
"""
    (args.out / "MODELS.md").write_text(f"""# Trained meikiocr models

{args.note}

| Role | File | Size | Parameters | SHA-256 (first 16) |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}

## Use them

**meikiocr (Python):** `MeikiOCR({", ".join(kw)})`

**meikiocr (CLI):** `meikiocr image.png {flags}`

**Hotaru:** copy the `.onnx` files (and `recognize-vertical.json`, if present) into `models/meiki-desktop/`, replacing
the files of the same name, then choose Settings > Text reader > Models > Desktop pages. `models/meiki/` keeps rtr46's
models for the Games setting. Vertical text needs Settings > Text reader > Read vertical text.
{ckpt_text}
## Licence

LGPL-3.0, like the upstream models. These were trained from scratch in `training/`, but they use the upstream
recognizers' vocabulary and were partly taught from the upstream models' output (pseudo-labels). See docs/training.md and
docs/benchmark.md for how they were made and measured.
""", encoding="utf-8")
    print(f"wrote {args.out}: " + ", ".join(p.name for p in sorted(args.out.iterdir())))


if __name__ == "__main__":
    main()
