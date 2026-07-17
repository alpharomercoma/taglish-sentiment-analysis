#!/bin/bash
# Session-independent guards so training survives Claude Code being closed:
#   1. caffeinate      — keeps the Mac awake (Colab keep-alive daemon needs it)
#   2. sync loop       — mirrors finished runs off the VM into runs_remote/
#
#   ./scripts/background_guard.sh start
#   ./scripts/background_guard.sh status
#   ./scripts/background_guard.sh stop
set -u
cd "$(dirname "$0")/.."
PIDDIR=.guard
mkdir -p "$PIDDIR" runs_remote

sync_loop() {
  while true; do
    colab ls -s senti content/runs 2>/dev/null | grep '/$' | tr -d '/' | while IFS= read -r d; do
      [ -n "$d" ] || continue
      mkdir -p "runs_remote/$d"
      if [ ! -f "runs_remote/$d/result.json" ]; then
        if colab download -s senti "content/runs/$d/result.json" "runs_remote/$d/result.json" >/dev/null 2>&1; then
          colab download -s senti "content/runs/$d/trainer_log.json" "runs_remote/$d/trainer_log.json" >/dev/null 2>&1 || true
          echo "$(date '+%H:%M:%S') RUN_DONE $d" >> runs_remote/sync.log
        fi
      fi
    done
    sleep 90
  done
}

case "${1:-status}" in
  start)
    if [ -f "$PIDDIR/caffeinate.pid" ] && kill -0 "$(cat $PIDDIR/caffeinate.pid)" 2>/dev/null; then
      echo "caffeinate already running (pid $(cat $PIDDIR/caffeinate.pid))"
    else
      nohup caffeinate -is >/dev/null 2>&1 &
      echo $! > "$PIDDIR/caffeinate.pid"
      echo "caffeinate started (pid $!)"
    fi
    if [ -f "$PIDDIR/sync.pid" ] && kill -0 "$(cat $PIDDIR/sync.pid)" 2>/dev/null; then
      echo "sync loop already running (pid $(cat $PIDDIR/sync.pid))"
    else
      ( sync_loop ) >/dev/null 2>&1 &
      echo $! > "$PIDDIR/sync.pid"
      disown 2>/dev/null || true
      echo "sync loop started (pid $!) -> runs_remote/sync.log"
    fi
    ;;
  stop)
    for p in caffeinate sync; do
      if [ -f "$PIDDIR/$p.pid" ]; then
        kill "$(cat $PIDDIR/$p.pid)" 2>/dev/null && echo "$p stopped" || echo "$p was not running"
        rm -f "$PIDDIR/$p.pid"
      fi
    done
    ;;
  status)
    for p in caffeinate sync; do
      if [ -f "$PIDDIR/$p.pid" ] && kill -0 "$(cat $PIDDIR/$p.pid)" 2>/dev/null; then
        echo "$p: running (pid $(cat $PIDDIR/$p.pid))"
      else
        echo "$p: NOT running"
      fi
    done
    ;;
esac
