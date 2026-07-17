"""Final evaluation on the held-out test set (run once for the chosen model).

Produces:
  reports/confusion_matrix.png   counts + row-% (combined, FiReCS, TweetEval)
  reports/loss_curve.png         training loss + val macro-F1 curves
  reports/reliability.png        confidence calibration + ECE, temperature fit on val
  reports/metrics.md             all metric tables (overall, per-class, slices)
  reports/test_predictions.parquet
  <model-dir>/temperature.json   temperature-scaling scalar fitted on val
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]

# dataviz reference palette (light mode)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SERIES1, SERIES2 = "#2a78d6", "#008300"
CMAP = LinearSegmentedColormap.from_list("seqblue", BLUE_RAMP)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.family": "sans-serif", "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": False, "figure.dpi": 150,
})


@torch.no_grad()
def predict(model_dir, texts, batch_size=64):
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device).eval()
    logits = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(list(texts[i:i + batch_size]), truncation=True,
                          max_length=128, padding=True, return_tensors="pt").to(device)
        logits.append(model(**batch).logits.float().cpu())
        if i % (batch_size * 40) == 0:
            print(f"[eval] {i}/{len(texts)}", flush=True)
    return torch.cat(logits).numpy()


def plot_confusion(frames, out_path):
    fig, axes = plt.subplots(1, len(frames), figsize=(5.4 * len(frames), 4.8))
    axes = np.atleast_1d(axes)
    for ax, (title, y_true, y_pred) in zip(axes, frames):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        row_pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(row_pct, cmap=CMAP, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                color = SURFACE if row_pct[i, j] > 0.55 else INK
                ax.text(j, i, f"{cm[i, j]:,}\n{row_pct[i, j]:.1%}",
                        ha="center", va="center", fontsize=11, color=color)
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{title}  (n={len(y_true):,})", color=INK, fontsize=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Confusion matrices — counts and row-%", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval] wrote {out_path}")


def plot_loss_curve(log_path, out_path):
    if not Path(log_path).exists():
        print(f"[eval] no trainer log at {log_path}, skipping loss curve")
        return
    hist = json.loads(Path(log_path).read_text())
    tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["step"], h["eval_loss"], h["eval_macro_f1"])
          for h in hist if "eval_loss" in h]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(*zip(*tr), color=SERIES1, lw=2, label="train loss")
    if ev:
        ax1.plot([e[0] for e in ev], [e[1] for e in ev], color=SERIES2, lw=2,
                 label="val loss")
    ax1.set_ylabel("cross-entropy loss")
    ax1.legend(frameon=False)
    ax1.grid(axis="y", color=GRID, lw=0.75)
    if ev:
        ax2.plot([e[0] for e in ev], [e[2] for e in ev], color=SERIES1, lw=2)
        best = max(ev, key=lambda e: e[2])
        ax2.annotate(f"best {best[2]:.4f}", (best[0], best[2]),
                     textcoords="offset points", xytext=(6, -12), color=INK2)
        ax2.scatter([best[0]], [best[2]], color=SERIES1, s=24, zorder=3)
    ax2.set_ylabel("val macro-F1")
    ax2.set_xlabel("optimizer step")
    ax2.grid(axis="y", color=GRID, lw=0.75)
    fig.suptitle("Training curves", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval] wrote {out_path}")


def fit_temperature(val_logits, val_labels):
    logits = torch.tensor(val_logits)
    labels = torch.tensor(val_labels.to_numpy())
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def ece(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total, out, bins = len(labels), 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            out += m.sum() / total * abs(correct[m].mean() - conf[m].mean())
            bins.append((lo, hi, conf[m].mean(), correct[m].mean(), int(m.sum())))
    return out, bins


def plot_reliability(bins_before, ece_before, bins_after, ece_after, out_path):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls="--", label="perfect")
    for bins, e, color, name in ((bins_before, ece_before, SERIES2, "raw"),
                                 (bins_after, ece_after, SERIES1, "temp-scaled")):
        ax.plot([b[2] for b in bins], [b[3] for b in bins], color=color, lw=2,
                marker="o", ms=5, label=f"{name} (ECE {e:.3f})")
    ax.set_xlabel("mean confidence (max softmax)")
    ax.set_ylabel("empirical accuracy")
    ax.set_title("Reliability diagram (test)", color=INK)
    ax.grid(color=GRID, lw=0.75)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[eval] wrote {out_path}")


def slice_table(df, by):
    rows = []
    for key, g in df.groupby(by):
        rows.append({
            by: key, "n": len(g),
            "accuracy": round(accuracy_score(g.label, g.pred), 4),
            "macro_f1": round(f1_score(g.label, g.pred, average="macro"), 4),
            "weighted_f1": round(f1_score(g.label, g.pred, average="weighted"), 4),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--test-file", default=str(ROOT / "data/processed/test.parquet"))
    ap.add_argument("--val-file", default=str(ROOT / "data/processed/val.parquet"))
    ap.add_argument("--trainer-log", default=None,
                    help="trainer_log.json for the loss curve (default: sibling of model dir)")
    args = ap.parse_args()
    model_dir = Path(args.model_dir)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    test = pd.read_parquet(args.test_file)
    val = pd.read_parquet(args.val_file)

    print(f"[eval] predicting val ({len(val)}) for temperature fit...")
    val_logits = predict(model_dir, val.text.tolist())
    print(f"[eval] predicting test ({len(test)})...")
    test_logits = predict(model_dir, test.text.tolist())

    temp = fit_temperature(val_logits, val.label)
    (model_dir / "temperature.json").write_text(json.dumps({"temperature": temp}))
    print(f"[eval] fitted temperature: {temp:.3f}")

    test = test.copy()
    test["pred"] = test_logits.argmax(axis=1)
    probs_raw = torch.softmax(torch.tensor(test_logits), dim=1).numpy()
    probs_cal = torch.softmax(torch.tensor(test_logits) / temp, dim=1).numpy()
    test["confidence"] = probs_cal.max(axis=1)
    test.to_parquet(reports / "test_predictions.parquet")

    # figures
    frames = [("All", test.label, test.pred)]
    for src in ("firecs", "tweeteval"):
        g = test[test.source == src]
        frames.append((f"{src}", g.label, g.pred))
    plot_confusion(frames, reports / "confusion_matrix.png")

    log_path = args.trainer_log or (model_dir.parent / "trainer_log.json")
    plot_loss_curve(log_path, reports / "loss_curve.png")

    e0, b0 = ece(probs_raw, test.label.to_numpy())
    e1, b1 = ece(probs_cal, test.label.to_numpy())
    plot_reliability(b0, e0, b1, e1, reports / "reliability.png")

    # metrics.md
    lines = [f"# Test-set evaluation — `{model_dir}`\n\n"]
    lines.append(f"- test rows: **{len(test):,}**  \n")
    lines.append(f"- accuracy: **{accuracy_score(test.label, test.pred):.4f}**  \n")
    lines.append(f"- macro F1: **{f1_score(test.label, test.pred, average='macro'):.4f}**  \n")
    lines.append(f"- weighted F1: **{f1_score(test.label, test.pred, average='weighted'):.4f}**  \n")
    lines.append(f"- temperature (fitted on val): **{temp:.3f}**, "
                 f"ECE raw **{e0:.4f}** -> calibrated **{e1:.4f}**\n\n")
    lines.append("## Per-class report\n\n```\n")
    lines.append(classification_report(test.label, test.pred,
                                       target_names=LABELS, digits=4))
    lines.append("```\n\n## Slices\n\n### By source\n\n")
    lines.append(slice_table(test, "source").to_markdown(index=False) + "\n\n")
    lines.append("### By language (heuristic)\n\n")
    lines.append(slice_table(test, "lang").to_markdown(index=False) + "\n\n")
    lines.append("### FiReCS slice per class (paper reference: weighted F1 0.84)\n\n```\n")
    fire = test[test.source == "firecs"]
    lines.append(classification_report(fire.label, fire.pred,
                                       target_names=LABELS, digits=4))
    lines.append("```\n")
    baselines = ROOT / "reports" / "baselines.json"
    if baselines.exists():
        lines.append("\n## Baseline comparison\n\n```json\n"
                     + baselines.read_text() + "\n```\n")
    (reports / "metrics.md").write_text("".join(lines))
    print(f"[eval] wrote {reports / 'metrics.md'}")


if __name__ == "__main__":
    main()
