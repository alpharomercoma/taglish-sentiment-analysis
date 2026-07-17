"""Export the final model to ONNX and dynamically quantize to int8."""

import argparse
import platform
from pathlib import Path

from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    onnx_dir = Path(args.out_dir or model_dir.parent / f"{model_dir.name}-onnx")
    int8_dir = onnx_dir.parent / f"{onnx_dir.name}-int8"

    print(f"[onnx] exporting {model_dir} -> {onnx_dir}")
    model = ORTModelForSequenceClassification.from_pretrained(model_dir, export=True)
    model.save_pretrained(onnx_dir)
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(onnx_dir)

    print(f"[onnx] int8 dynamic quantization -> {int8_dir}")
    quantizer = ORTQuantizer.from_pretrained(onnx_dir)
    if platform.machine() in ("arm64", "aarch64"):
        qconfig = AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
    else:
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=int8_dir, quantization_config=qconfig)
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(int8_dir)
    print("[onnx] done")


if __name__ == "__main__":
    main()
