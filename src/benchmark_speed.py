"""CPU inference benchmark: single-text latency (p50/p95) and batch throughput,
PyTorch vs ONNX int8. Uses real test texts so tokenization cost is realistic.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def bench(tag, tokenizer, forward, texts, batch_texts, n_single=200):
    for t in texts[:10]:  # warmup
        forward(tokenizer(t, truncation=True, max_length=128, return_tensors="pt"))
    lat = []
    for t in texts[:n_single]:
        t0 = time.perf_counter()
        forward(tokenizer(t, truncation=True, max_length=128, return_tensors="pt"))
        lat.append((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    n_batched = 0
    for i in range(0, len(batch_texts), 32):
        chunk = batch_texts[i:i + 32]
        forward(tokenizer(chunk, truncation=True, max_length=128, padding=True,
                          return_tensors="pt"))
        n_batched += len(chunk)
    throughput = n_batched / (time.perf_counter() - t0)
    result = {
        "p50_ms": round(float(np.percentile(lat, 50)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "batch32_texts_per_s": round(throughput, 1),
    }
    print(f"[bench] {tag}: {result}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--onnx-int8-dir", default=None)
    ap.add_argument("--test-file", default=str(ROOT / "data/processed/test.parquet"))
    args = ap.parse_args()

    texts = pd.read_parquet(args.test_file).text.sample(1000, random_state=42).tolist()
    results = {"cpu_threads": torch.get_num_threads()}

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).eval()

    @torch.no_grad()
    def torch_fwd(enc):
        return model(**enc).logits

    results["pytorch_cpu"] = bench("pytorch_cpu", tok, torch_fwd, texts, texts)

    if args.onnx_int8_dir and Path(args.onnx_int8_dir).exists():
        from optimum.onnxruntime import ORTModelForSequenceClassification
        ort = ORTModelForSequenceClassification.from_pretrained(args.onnx_int8_dir)
        otok = AutoTokenizer.from_pretrained(args.onnx_int8_dir)

        def ort_fwd(enc):
            return ort(**enc).logits

        results["onnx_int8_cpu"] = bench("onnx_int8_cpu", otok, ort_fwd, texts, texts)

    out = ROOT / "reports" / "speed_benchmark.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"[bench] written to {out}")


if __name__ == "__main__":
    main()
