# Tagalog / Taglish / English Sentiment Classifier

3-class sentiment (negative / neutral / positive) with calibrated confidence
scores, for Filipino social-media/review text in Tagalog, Taglish, and English.
Fine-tuned encoder, selected empirically from three candidates; trained on a
Colab T4 via the `colab` CLI; inference targets real-time CPU.

## Data

| Source | Role | Labels | License |
|---|---|---|---|
| [ccosme/FiReCS](https://huggingface.co/datasets/ccosme/FiReCS) | train/val/test | human 3-class, Taglish/Tagalog reviews (α=0.83) | CC-BY-4.0 |
| [cardiffnlp/tweet_eval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) `sentiment` | train/val/test | human 3-class, English tweets | unknown (SemEval academic) |
| [scaredmeow/shopee-reviews-tl-stars](https://huggingface.co/datasets/scaredmeow/shopee-reviews-tl-stars) | **train only** | weak (1-2★→neg, 3★→neu, 4-5★→pos) | MPL-2.0 |

Contamination controls (details + counts in `reports/data_audit.md`):
one shared normalizer for every source (`src/normalize.py` — also applied at
inference); within/cross-split exact dedup with conflicting-gold drops; MinHash
near-dup removal train→val/test (catches FiReCS↔Shopee overlap — both scraped
Shopee PH); weak labels never in val/test; language-stratified caps so English
doesn't dominate. Do **not** add `ccosme/SentiTaglishProductsAndServices` — it
is a superset of FiReCS (self-contamination).

## Pipeline

```bash
uv sync                                       # env (Python 3.12)
uv run python src/prepare_data.py             # download, dedup, audit report
uv run python src/baselines.py                # majority + TF-IDF floor
# training on Colab T4 (see RESUME.md for the exact stage commands):
#   src/sweep.py screen|sweep|ablation        # resume-safe run orchestration
uv run python src/evaluate.py --model-dir models/final       # one-shot test eval
uv run python src/export_onnx.py --model-dir models/final    # ONNX + int8
uv run python src/benchmark_speed.py --model-dir models/final --onnx-int8-dir models/final-onnx-int8
uv run python src/predict.py "ang ganda pero late dumating"  # CLI inference
```

Training loss is logged every `--logging-steps` (default 50) optimizer steps;
curves are saved by `evaluate.py` to `reports/loss_curve.png`.

## Outputs

- `reports/data_audit.md` — label/language/source tables, dedup counts, spot checks
- `reports/metrics.md` — accuracy, per-class P/R/F1, macro/weighted F1, slices per language & source
- `reports/confusion_matrix.png` — counts + row-% (combined, FiReCS, TweetEval)
- `reports/loss_curve.png`, `reports/reliability.png` (calibration + ECE)
- `reports/speed_benchmark.json` — CPU p50/p95 latency, throughput, PyTorch vs ONNX int8
- `models/final` (+ `-onnx`, `-onnx-int8`) — deployable artifacts; `temperature.json` for calibrated confidence

## Results (2026-07-17)

Final model: `cardiffnlp/twitter-xlm-roberta-base-sentiment` fine-tuned 3 epochs,
lr 1e-5, batch 32, seq 128, class-weighted loss, early stopping on val macro-F1.
Chosen over 10 rival runs (2 other base models screened, 8-config sweep) and a
Shopee-weak-label ablation (tie → weak labels dropped from the final recipe).

| metric | value |
|---|---|
| test accuracy / macro-F1 / weighted-F1 | 0.7257 / **0.7292** / 0.7244 |
| FiReCS slice weighted-F1 (paper ref 0.84, single-domain) | **0.8210** |
| slices: Tagalog / Taglish / English macro-F1 | 0.813 / 0.817 / 0.700 |
| TF-IDF baseline test macro-F1 | 0.6322 |
| calibration ECE (temp 1.074, fitted on val) | 0.047 → **0.035** |
| CPU latency p50/p95 (M5, single text) | PyTorch 11.8/16.5 ms; **ONNX int8 5.1/8.8 ms** |
| int8 accuracy cost (full test set) | macro-F1 0.7292 → 0.7282 (−0.001) |
| artifact size | 1.1 GB fp32 → 287 MB int8 |

Benchmark numbers are from an Apple M5; re-run `benchmark_speed.py` on the
actual serving hardware before committing to latency SLOs.

## Disconnection safety

See `RESUME.md`: every stage is resume-safe, finished-run artifacts auto-sync
to `runs_remote/`, and `scripts/restore_session.sh` rebuilds the Colab session
after a VM loss. `scripts/background_guard.sh start|status|stop` keeps the Mac
awake and syncing independently of any Claude/terminal session.
