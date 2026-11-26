# ./training/rec/vocab.py
"""The recognizers' vocabulary: the teacher's code-point table (`char_code_lut` in the upstream ONNX
recognizers, 4372 entries; class i is code point lut[i]). Students use the same table, so they emit
exactly the characters the teacher can, and drop into the pipeline with the same output contract."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def teacher_model_path(vertical):
    from meikiocr.ocr import REC_MODEL_NAME, REC_MODEL_REPO, VREC_MODEL_NAME
    from huggingface_hub import hf_hub_download
    name = VREC_MODEL_NAME if vertical else REC_MODEL_NAME
    try:
        return hf_hub_download(repo_id=REC_MODEL_REPO, filename=name, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id=REC_MODEL_REPO, filename=name)


def teacher_lut(vertical=True):
    """np.int64 array of code points, index = class."""
    import onnx
    from onnx import numpy_helper
    model = onnx.load(teacher_model_path(vertical))
    for init in model.graph.initializer:
        if init.name == "char_code_lut":
            return numpy_helper.to_array(init).astype(np.int64)
    raise KeyError("char_code_lut not found in the teacher model")


def load_vocab(vertical=True):
    """(lut, {code point: class index})."""
    lut = teacher_lut(vertical)
    return lut, {int(c): i for i, c in enumerate(lut)}
