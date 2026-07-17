#!/bin/bash
# Disaster recovery: re-provision the Colab T4 and restore state so the sweep
# resumes exactly where it left off (completed runs are skipped via their
# synced result.json files in runs_remote/).
#
#   ./scripts/restore_session.sh          # provision + restore
#
# Then re-run whatever stage was in flight, e.g.:
#   echo 'import subprocess,sys; subprocess.run([sys.executable,"src/sweep.py","screen"],cwd="/content")' | colab exec -s senti
set -euo pipefail
cd "$(dirname "$0")/.."

S=senti
colab sessions | grep -q "\[$S\]" || colab new -s $S --gpu T4

echo "import os; [os.makedirs(f'/content/{d}', exist_ok=True) for d in ('src','data/processed','runs')]; print('dirs ok')" | colab exec -s $S

for f in train.py sweep.py; do
  colab upload -s $S src/$f content/src/$f
done
for f in train.parquet val.parquet test.parquet; do
  colab upload -s $S data/processed/$f content/data/processed/$f
done

# restore completed-run markers so sweep.py skips them
if [ -d runs_remote ]; then
  for d in runs_remote/*/; do
    name=$(basename "$d")
    if [ -f "$d/result.json" ]; then
      echo "import os; os.makedirs('/content/runs/$name', exist_ok=True)" | colab exec -s $S
      colab upload -s $S "$d/result.json" "content/runs/$name/result.json"
      echo "restored $name"
    fi
  done
fi
echo "session restored."
