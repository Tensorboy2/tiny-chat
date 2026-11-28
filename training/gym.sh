#!/usr/bin/env bash
# The "gym": continuous training of the v2 chat model at low priority.
#
#   ./gym.sh start     start (or resume) training in the background
#   ./gym.sh status    is it running, latest steps and validation losses
#   ./gym.sh stop      stop it (resume later with start; nothing is lost but the last few minutes)
#   ./gym.sh release   pause, branch a cooled-down release model off the latest checkpoint,
#                      export it for the browser, then resume training
set -euo pipefail
cd "$(dirname "$0")"

MODEL=(--data data_chat --ckpt checkpoints_chat --schedule wsd
       --d_model 256 --n_layers 8 --n_heads 8 --ctx 512 --bs 32 --lr 1.5e-3 --warmup 500)
LOG=gym.log

pid() { pgrep -f "train.py --data data_chat" | head -1 || true; }

case "${1:-status}" in
  start)
    if [ -n "$(pid)" ]; then echo "already running (pid $(pid))"; exit 0; fi
    # nice from the start, so every thread (including NumPy's helper pool) runs at low priority
    setsid nohup nice -n 10 python3 train.py "${MODEL[@]}" --steps 0 --threads 12 \
      --eval_every 500 --compile --resume >> "$LOG" 2>&1 < /dev/null &
    sleep 2
    echo "started (pid $(pid)); log: training/$LOG"
    ;;
  stop)
    if [ -z "$(pid)" ]; then echo "not running"; exit 0; fi
    kill "$(pid)"
    echo "stopped; resumes from the last checkpoint (saved every 500 steps)"
    ;;
  status)
    [ -n "$(pid)" ] && echo "running (pid $(pid))" || echo "not running"
    grep -E "^step" "$LOG" 2>/dev/null | tail -1 || true
    grep -E "^== step" "$LOG" 2>/dev/null | tail -3 || true
    ;;
  release)
    was_running=$([ -n "$(pid)" ] && echo yes || echo no)
    [ "$was_running" = yes ] && kill "$(pid)" && sleep 3
    python3 train.py "${MODEL[@]}" --release "${2:-600}" --threads 16 --eval_every 100000 2>&1 \
      | grep -v -i warn | tee -a "$LOG" | grep -E "^== |saved"
    python3 export.py --ckpt checkpoints_chat/release.pt --data data_chat --out ../public/model-chat
    [ "$was_running" = yes ] && "$0" start
    ;;
  *)
    echo "usage: $0 start|status|stop|release [cooldown-steps]"; exit 1 ;;
esac
