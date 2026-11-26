# ./training/det/export.py
"""
Export a trained detector checkpoint to ONNX and check it against PyTorch.

    .venv-train/Scripts/python training/det/export.py training/runs/run1/best.pt --out models/det-seg.onnx

The ONNX model takes `images` float32 [N, 3, H, W] (BGR in [0, 1], H and W multiples of 32, both
dynamic) and returns `prob` float32 [N, 1, H/stride, W/stride]. meikiocr recognizes this one-4D-output
signature as a segmentation detector (MeikiOCR(det_model=...)).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import TextDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = ck["config"]
    model = TextDetector(cfg["variant"], cfg["stride"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, 544, 960)
    torch.onnx.export(model, dummy, str(args.out), input_names=["images"], output_names=["prob"],
                      dynamic_axes={"images": {0: "N", 2: "H", 3: "W"}, "prob": {0: "N", 2: "h", 3: "w"}},
                      opset_version=args.opset, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    worst = 0.0
    for h, w in ((544, 960), (736, 1280), (320, 640), (1088, 1920)):
        x = torch.rand(1, 3, h, w)
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run(None, {"images": x.numpy()})[0]
        assert got.shape == ref.shape == (1, 1, h // cfg["stride"], w // cfg["stride"]), (got.shape, ref.shape)
        worst = max(worst, float(np.abs(got - ref).max()))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params, "
          f"iter {ck.get('iter')}); max |onnx - torch| = {worst:.2e}")
    if worst > 1e-4:
        sys.exit("error: ONNX output differs from PyTorch by more than 1e-4")


if __name__ == "__main__":
    main()
