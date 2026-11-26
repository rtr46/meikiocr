# ./tools/quantize/quantize.py
"""
Write quantized variants of the meikiocr models, to score with bench/evaluate.py --det-model/--rec-model/--vrec-model.

Usage:
    pip install onnx                       # needed by onnxruntime.quantization (not a package dependency)
    python tools/quantize/quantize.py --out models/quantized
    python bench/evaluate.py --data bench/data/synth-v2 --provider CPUExecutionProvider \\
        --det-model models/quantized/det.int8.onnx --compare bench/results/v2-python.json

Variants (per model: det, rec, vrec):
    <model>.int8.onnx        dynamic INT8: weights stored as int8, activations quantized at run time
                             (MatMul and Gemm only; ONNX Runtime's dynamic Conv path is slow on CPU)
    <model>.int8conv.onnx    the same, Conv included
    <model>.fp16.onnx        weights and activations in float16, inputs and outputs kept float32
                             (only useful on GPU providers; CPUs have few float16 kernels)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from meikiocr import ocr as m  # noqa: E402

MODELS = {
    "det": (m.DET_MODEL_REPO, m.DET_MODEL_NAME),
    "rec": (m.REC_MODEL_REPO, m.REC_MODEL_NAME),
    "vrec": (m.REC_MODEL_REPO, m.VREC_MODEL_NAME),
}


def int8(src, dst, op_types):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    try:
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8, op_types_to_quantize=op_types)
    finally:
        pre.unlink(missing_ok=True)


def fp16(src, dst):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True,
                                     op_block_list=["GridSample", "TopK", "Resize"])
    onnx.save(model, str(dst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default="det,rec,vrec")
    ap.add_argument("--variants", default="int8,int8conv,fp16")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for name in args.models.split(","):
        src = Path(m._get_model_path(*MODELS[name]))
        for variant in args.variants.split(","):
            dst = args.out / f"{name}.{variant}.onnx"
            if variant == "int8":
                int8(src, dst, ["MatMul", "Gemm"])
            elif variant == "int8conv":
                int8(src, dst, ["MatMul", "Gemm", "Conv"])
            elif variant == "fp16":
                fp16(src, dst)
            else:
                sys.exit(f"unknown variant {variant}")
            print(f"{dst}: {src.stat().st_size / 1e6:.1f} -> {dst.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
