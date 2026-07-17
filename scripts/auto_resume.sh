#!/bin/bash
# Autonomous supervisor: keeps the training pipeline alive until the sweep (8
# configs) AND the ablation have all completed and synced to runs_remote/.
# Survives VM reclaims (re-provisions + restores) and needs no human/Claude.
# Log: runs_remote/auto_resume.log
set -u
cd "$(dirname "$0")/.."
LOG=runs_remote/auto_resume.log
mkdir -p runs_remote
log() { echo "$(date '+%F %H:%M:%S') $*" >> "$LOG"; }

done_all() {
  local n=0
  for lr in 1e-05 2e-05 3e-05 5e-05; do
    for bs in 16 32; do
      [ -f "runs_remote/sweep-xlmr-sent-lr${lr}-bs${bs}/result.json" ] && n=$((n+1))
    done
  done
  [ "$n" -eq 8 ] && [ -f "runs_remote/ablate-noshopee-xlmr-sent/result.json" ]
}

./scripts/background_guard.sh start >> "$LOG" 2>&1   # idempotent: caffeinate + sync
idle_polls=0
log "supervisor started"

while ! done_all; do
  status=$(colab status -s senti 2>&1 || true)
  if ! echo "$status" | grep -q "Hardware"; then
    log "no live session; provisioning T4..."
    if colab new -s senti --gpu T4 >> "$LOG" 2>&1; then
      log "provisioned; restoring state..."
      ./scripts/restore_session.sh >> "$LOG" 2>&1
      log "launching remote chain"
      nohup colab exec -s senti -f scripts/remote_chain.py >> "$LOG" 2>&1 &
      idle_polls=0
    else
      log "provision failed (slot still held or quota); retry in 180s"
    fi
  elif echo "$status" | grep -q "Status: IDLE"; then
    idle_polls=$((idle_polls + 1))
    if [ "$idle_polls" -ge 2 ]; then
      log "session idle but work incomplete; (re)launching remote chain"
      nohup colab exec -s senti -f scripts/remote_chain.py >> "$LOG" 2>&1 &
      idle_polls=0
    fi
  else
    idle_polls=0
  fi
  sleep 180
done

log "ALL_DONE: 8 sweep configs + ablation synced"
