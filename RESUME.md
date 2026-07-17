# Disconnection recovery

Every layer of this project is resumable. What survives what:

| Failure | What's lost | Recovery |
|---|---|---|
| `colab exec` stream drops (laptop sleep, network) | nothing — the remote kernel keeps executing | `colab status -s senti` until IDLE, then continue |
| Remote kernel restart (OOM, crash) mid-run | nothing — Trainer checkpoints survive on disk | re-run the same stage; `train.py` auto-resumes from the last checkpoint, finished runs are skipped |
| **Colab VM reclaimed / session dies** | VM disk (checkpoints, un-downloaded models) | `./scripts/restore_session.sh` re-provisions, re-uploads data + completed-run markers from `runs_remote/`; sweep skips finished runs and redoes only the interrupted one |
| Local Claude session ends | nothing durable | all state is in git-trackable files: `data/processed/`, `runs_remote/`, `reports/`, `RESUME.md` |

## Standing protections
- `./scripts/background_guard.sh start` runs a **session-independent** (nohup'd) caffeinate + sync loop: the Mac stays awake (the Colab keep-alive daemon dies if it sleeps, and Google then reclaims the VM) and every finished run's `result.json` + `trainer_log.json` lands in `runs_remote/` within ~90 s (log: `runs_remote/sync.log`). Check with `status`, clean up with `stop`.
- Closing Claude Code disrupts nothing: training runs on the VM, the keep-alive daemon and the guard are detached local processes. The Mac must stay powered on and online, though — the keep-alive daemon is local, so a shutdown eventually loses the VM (recoverable via restore_session.sh, minus in-flight runs).
- Final model weights are downloaded from the VM immediately when a stage finishes — never left only on the VM overnight.

## Stage commands (all resume-safe, re-run as-is)
```bash
echo 'import subprocess,sys; subprocess.run([sys.executable,"src/sweep.py","screen"],cwd="/content")' | colab exec -s senti
echo 'import subprocess,sys; subprocess.run([sys.executable,"src/sweep.py","sweep","--model","<KEY>"],cwd="/content")' | colab exec -s senti
echo 'import subprocess,sys; subprocess.run([sys.executable,"src/sweep.py","ablation","--model","<KEY>","--lr","<LR>","--batch-size","<BS>"],cwd="/content")' | colab exec -s senti
```
When everything is done: `colab stop -s senti` (idle VMs burn compute units).
