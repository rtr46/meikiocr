# ./training/rec/export.py
"""
Export a trained recognizer checkpoint to ONNX in the upstream recognizers' contract and check it.

    .venv-train/Scripts/python training/rec/export.py training/runs/vrec1/best.pt --out vrec-student.onnx

The file drops into meikiocr (MeikiOCR(vrec_model=...) / rec_model=...) and Hotaru unchanged:
inputs `images` float32 [N, 3, H, W] and `orig_target_sizes` int64 [1, 2]; outputs `char_codes`
int64 [N, K], `boxes` float32 [N, K, 4], `scores` float32 [N, K] (K = 24 vertical, 48 horizontal).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from model import Exported, Recognizer  # noqa: E402
from vocab import load_vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    cfg = ck["config"]
    vertical = cfg["vertical"]
    lut, _ = load_vocab(vertical)
    model = Recognizer(len(lut), vertical, cfg.get("width", 1.0), cfg.get("dim", 192), cfg.get("layers", 2))
    model.load_state_dict(ck["model"])
    model.eval()
    top_k = 24 if vertical else 48
    exported = Exported(model, lut, top_k).eval()

    h, w = (480, 32) if vertical else (32, 960)
    dummy = (torch.rand(2, 3, h, w), torch.tensor([[w, h]], dtype=torch.int64))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(exported, dummy, str(args.out), input_names=["images", "orig_target_sizes"],
                      output_names=["char_codes", "boxes", "scores"],
                      # orig_target_sizes: Hotaru passes one row per image, meikiocr one row for the batch (as the
                      # upstream models allow); its own symbol, so it needn't equal N
                      dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "S"}, "char_codes": {0: "N"},
                                    "boxes": {0: "N"}, "scores": {0: "N"}},
                      opset_version=args.opset, dynamo=False)

    import onnx
    m = onnx.load(str(args.out))
    meta = {"meikiocr.student": f"training/rec {args.checkpoint.parent.name} iter {ck.get('iter')}"}
    if vertical:  # trained on segmentation-detector boxes: read them as they are (meikiocr/ocr.py VREC_SEG_CROP)
        meta["meikiocr.vrec_seg_crop"] = "0,0"
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.save(m, str(args.out))

    import onnxruntime as ort
    sess = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    assert sess.get_modelmeta().custom_metadata_map.get("meikiocr.student")
    worst, mismatched = 0.0, 0
    for n, rows in ((1, 1), (5, 1), (5, 5)):  # sizes as meikiocr passes them (one row) and as Hotaru does (one per image)
        x = torch.rand(n, 3, h, w) * (torch.rand(n, 1, 1, 1) > 0.5)
        size = torch.tensor([[w, h]] * rows, dtype=torch.int64)
        with torch.no_grad():
            ref = [t.numpy() for t in exported(x, size)]
        got = sess.run(None, {"images": x.numpy(), "orig_target_sizes": size.numpy()})
        assert got[0].shape == (n, top_k) and got[1].shape == (n, top_k, 4) and got[2].shape == (n, top_k)
        worst = max(worst, float(np.abs(got[2] - ref[2]).max()))
        # codes/boxes may differ only where scores tie (e.g. all-zero slots)
        live = ref[2] > 1e-3
        mismatched += int((got[0][live] != ref[0][live]).sum())
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params, "
          f"iter {ck.get('iter')}); max |onnx - torch| score = {worst:.2e}, code mismatches on live slots = {mismatched}")
    if worst > 1e-3 or mismatched:
        sys.exit("error: ONNX output differs from PyTorch")


if __name__ == "__main__":
    main()
