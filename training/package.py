# ./training/package.py
"""
Collect trained models into a folder that drops into Hotaru (models/meiki/) and works with meikiocr.

    python training/package.py --out training/release/2026-11-27 \
        --det training/runs/det-tight-ft/det-seg.onnx --vrec training/runs/vrec-ft/vrec.onnx

Each given model is copied under Hotaru's file name (detect.onnx, recognize.onnx,
recognize-vertical.onnx); a slot that isn't given keeps the upstream model and gets no file. A vertical
model whose ONNX metadata sets meikiocr.vrec_seg_crop (the students from training/rec/) also gets
recognize-vertical.json, the sidecar Hotaru reads instead (it can't read ONNX metadata). MODELS.md lists
each file's source, size, parameter count and SHA-256, and how to use the folder.
"""

import argparse
import hashlib
import shutil
from pathlib import Path

NAMES = {"det": "detect.onnx", "rec": "recognize.onnx", "vrec": "recognize-vertical.onnx"}
ROLES = {"det": "detector", "rec": "horizontal recognizer", "vrec": "vertical recognizer"}


def describe(path):
    import onnx
    m = onnx.load(str(path))
    params = sum(int(__import__("numpy").prod(t.dims)) for t in m.graph.initializer)
    meta = {p.key: p.value for p in m.metadata_props}
    return params, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--det", type=Path); ap.add_argument("--rec", type=Path); ap.add_argument("--vrec", type=Path)
    ap.add_argument("--note", default="", help="a line for MODELS.md (e.g. how they were chosen)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows, kw = [], []
    for slot in ("det", "rec", "vrec"):
        src = getattr(args, slot)
        if src is None:
            rows.append(f"| {ROLES[slot]} | upstream (not replaced) | | | |")
            continue
        dst = args.out / NAMES[slot]
        shutil.copyfile(src, dst)
        params, meta = describe(dst)
        sha = hashlib.sha256(dst.read_bytes()).hexdigest()
        rows.append(f"| {ROLES[slot]} | `{NAMES[slot]}` from `{src.as_posix()}` | {dst.stat().st_size / 1e6:.1f} MB "
                    f"| {params / 1e6:.2f} M | `{sha[:16]}` |")
        kw.append(f"{slot}_model=r\"{dst.resolve()}\"")
        if slot == "vrec" and "meikiocr.vrec_seg_crop" in meta:
            x1, x2 = (float(v) for v in meta["meikiocr.vrec_seg_crop"].split(","))
            (args.out / "recognize-vertical.json").write_text(f'{{"segCrop": [{x1:g}, {x2:g}]}}\n', encoding="utf-8")
    flags = " ".join(f"--{slot.replace('_', '-')}-model {args.out.as_posix()}/{NAMES[slot]}"
                     for slot in ("det", "rec", "vrec") if getattr(args, slot))
    (args.out / "MODELS.md").write_text(f"""# Trained meikiocr models

{args.note}

| Role | File | Size | Parameters | SHA-256 (first 16) |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}

## Use them

**meikiocr (Python):** `MeikiOCR({", ".join(kw)})`

**meikiocr (CLI):** `meikiocr image.png {flags}`

**Hotaru:** copy the `.onnx` files (and `recognize-vertical.json`, if present) into `models/meiki/`, replacing the
files of the same name, on a branch that has the segmentation-detector support (`feat/meiki-seg-detector`). Back up
the originals first, or restore them with `git checkout -- models/meiki/`. Vertical text needs Settings > Text
reader > Read vertical text.

The upstream models are LGPL-3.0. These were trained from scratch in `training/`, but they use the upstream
recognizers' vocabulary and were partly taught from the upstream models' output (pseudo-labels); decide on a
licence before distributing them. See docs/training.md and docs/benchmark.md for how they were made and measured.
""", encoding="utf-8")
    print(f"wrote {args.out}: " + ", ".join(p.name for p in sorted(args.out.iterdir())))


if __name__ == "__main__":
    main()
