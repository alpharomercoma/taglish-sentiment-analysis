"""Orchestrate screen / sweep / ablation stages. Resume-safe: a run whose
result.json exists is skipped, so a Colab disconnect just means re-running the
same command.

  python src/sweep.py screen                 # 3 candidate models, 1 config
  python src/sweep.py sweep --model rob-tl   # lr x batch grid on one model
  python src/sweep.py ablation --model rob-tl --lr 2e-5 --batch-size 32
  python src/sweep.py leaderboard            # all runs sorted by val macro-F1
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

MODELS = {
    "xlmr-sent": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "rob-tl": "jcblaise/roberta-tagalog-base",
    "dmbert": "distilbert-base-multilingual-cased",
}
RUNS = Path("runs")


def run_one(name, model, lr, batch_size, epochs, extra=()):
    out = RUNS / name
    if (out / "result.json").exists():
        print(f"[sweep] skip {name} (already done)", flush=True)
    else:
        cmd = [sys.executable, "src/train.py", "--model", model,
               "--output-dir", str(out), "--lr", str(lr),
               "--batch-size", str(batch_size), "--epochs", str(epochs),
               *extra]
        print(f"[sweep] RUN {name}: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    return json.loads((out / "result.json").read_text())


def leaderboard():
    rows = []
    for rj in sorted(RUNS.glob("*/result.json")):
        r = json.loads(rj.read_text())
        rows.append({
            "run": rj.parent.name,
            "model": r["model"].split("/")[-1],
            "lr": r["lr"], "bs": r["batch_size"], "ep": r["epochs"],
            "excl": ",".join(r.get("exclude_source", [])) or "-",
            "val_macro_f1": r["val"].get("eval_macro_f1"),
            "val_acc": r["val"].get("eval_accuracy"),
        })
    rows.sort(key=lambda r: -(r["val_macro_f1"] or 0))
    w = max((len(r["run"]) for r in rows), default=10)
    print(f"{'run':<{w}}  {'model':<28} {'lr':>7} {'bs':>3} {'ep':>4} "
          f"{'excl':>7} {'val_mF1':>8} {'val_acc':>8}")
    for r in rows:
        print(f"{r['run']:<{w}}  {r['model']:<28} {r['lr']:>7} {r['bs']:>3} "
              f"{r['ep']:>4} {r['excl']:>7} {r['val_macro_f1']:>8.4f} "
              f"{r['val_acc']:>8.4f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "sweep", "ablation", "leaderboard"])
    ap.add_argument("--model", choices=list(MODELS), help="model key for sweep/ablation")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if args.stage == "screen":
        for key, repo in MODELS.items():
            run_one(f"screen-{key}", repo, lr=2e-5, batch_size=32, epochs=2)
        leaderboard()
    elif args.stage == "sweep":
        assert args.model, "--model required"
        for lr in (1e-5, 2e-5, 3e-5, 5e-5):
            for bs in (16, 32):
                run_one(f"sweep-{args.model}-lr{lr}-bs{bs}", MODELS[args.model],
                        lr=lr, batch_size=bs, epochs=3)
        leaderboard()
    elif args.stage == "ablation":
        assert args.model, "--model required"
        run_one(f"ablate-noshopee-{args.model}", MODELS[args.model],
                lr=args.lr, batch_size=args.batch_size, epochs=3,
                extra=("--exclude-source", "shopee"))
        leaderboard()
    else:
        leaderboard()


if __name__ == "__main__":
    main()
