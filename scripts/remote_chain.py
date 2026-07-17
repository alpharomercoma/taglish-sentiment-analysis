"""Runs ON the Colab VM (via `colab exec -f`): full sweep, then the Shopee
ablation using the best sweep config. Resume-safe — finished runs are skipped
by sweep.py, so this file can be re-executed after any interruption."""

import json
import subprocess
import sys
from pathlib import Path

r = subprocess.run([sys.executable, "src/sweep.py", "sweep", "--model", "xlmr-sent"],
                   cwd="/content")
print("SWEEP_EXIT", r.returncode, flush=True)

runs = {p.parent.name: json.loads(p.read_text())
        for p in Path("/content/runs").glob("*/result.json")}
cand = {n: x for n, x in runs.items()
        if n.startswith("sweep-") or n.startswith("screen-xlmr")}
best_name, best = max(cand.items(), key=lambda kv: kv[1]["val"]["eval_macro_f1"])
print("BEST_CONFIG", best_name, best["val"]["eval_macro_f1"],
      "lr", best["lr"], "bs", best["batch_size"], flush=True)

r2 = subprocess.run([sys.executable, "src/sweep.py", "ablation", "--model", "xlmr-sent",
                     "--lr", str(best["lr"]), "--batch-size", str(best["batch_size"])],
                    cwd="/content")
print("CHAIN_DONE sweep_exit", r.returncode, "ablation_exit", r2.returncode, flush=True)
