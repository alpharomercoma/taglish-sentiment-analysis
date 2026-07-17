"""Fine-tune a sentiment classifier. Runs locally (MPS/CPU smoke tests) and on
Colab T4 (fp16). Training loss is logged every --logging-steps steps; the full
log history is saved to <output-dir>/trainer_log.json and the best-checkpoint
val metrics to <output-dir>/result.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-file", default="data/processed/train.parquet")
    ap.add_argument("--val-file", default="data/processed/val.parquet")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--logging-steps", type=int, default=50)
    ap.add_argument("--eval-steps", type=int, default=200)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude-source", nargs="*", default=[],
                    help="e.g. --exclude-source shopee for the ablation")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1,
                    help="smoke tests: cap optimizer steps")
    ap.add_argument("--max-train-samples", type=int, default=0)
    return ap.parse_args()


class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, **kw):
        super().__init__(**kw)
        self._cw = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = self._cw.to(outputs.logits.device) if self._cw is not None else None
        loss = F.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    per_class = f1_score(labels, preds, average=None, labels=[0, 1, 2])
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "weighted_f1": f1_score(labels, preds, average="weighted"),
        **{f"f1_{ID2LABEL[i]}": per_class[i] for i in range(3)},
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(args.train_file)
    val_df = pd.read_parquet(args.val_file)
    if args.exclude_source:
        before = len(train_df)
        train_df = train_df[~train_df.source.isin(args.exclude_source)]
        print(f"[train] excluded {args.exclude_source}: {before} -> {len(train_df)} rows")
    if args.max_train_samples:
        train_df = train_df.sample(args.max_train_samples, random_state=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=ID2LABEL,
        label2id={v: k for k, v in ID2LABEL.items()},
        ignore_mismatched_sizes=True,
    )

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.seq_len)

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(tok, batched=True)
    val_ds = Dataset.from_pandas(val_df[["text", "label"]]).map(tok, batched=True)

    class_weights = None
    if not args.no_class_weights:
        counts = train_df.label.value_counts().sort_index().to_numpy()
        w = counts.sum() / (3 * counts)
        class_weights = torch.tensor(w, dtype=torch.float32)
        print(f"[train] class weights: {w.round(3).tolist()}")

    fp16 = torch.cuda.is_available()
    targs = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=128,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=fp16,
        seed=args.seed,
        report_to=[],
        dataloader_num_workers=2,
    )
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    # disconnection-proofing: if a previous attempt left checkpoints (kernel
    # restart mid-run), resume from the last one instead of starting over
    has_ckpt = any((out / "checkpoints").glob("checkpoint-*"))
    if has_ckpt:
        print("[train] found existing checkpoint, resuming", flush=True)
    trainer.train(resume_from_checkpoint=has_ckpt)

    val_metrics = trainer.evaluate()
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(str(out / "final"))
    (out / "trainer_log.json").write_text(json.dumps(trainer.state.log_history))
    result = {
        "model": args.model,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seq_len": args.seq_len,
        "exclude_source": args.exclude_source,
        "class_weights": not args.no_class_weights,
        "seed": args.seed,
        "val": {k: round(v, 4) for k, v in val_metrics.items()
                if isinstance(v, (int, float))},
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[train] done. val macro_f1={val_metrics.get('eval_macro_f1'):.4f} "
          f"-> {out / 'result.json'}")


if __name__ == "__main__":
    main()
