#!/usr/bin/env bash
# The "gym": continuous training of the chat model at low priority.
# Trains v3 by default; GYM=v2 ./gym.sh ... for the v2 run.
#
#   ./gym.sh start     start (or resume) training in the background
#   ./gym.sh status    is it running, latest steps and validation losses
#   ./gym.sh stop      stop it (resume later with start; nothing is lost but the last few minutes)
#   ./gym.sh release   pause, branch a cooled-down release model off the latest checkpoint,
#                      export it for the browser, then resume training
set -euo pipefail
cd "$(dirname "$0")"

case "${GYM:-v3}" in
  v2) DATA=data_chat; CKPT=checkpoints_chat; OUT=../public/model-chat; LOG=gym.log; EXTRA=() ;;
  v3) DATA=data_v3; CKPT=checkpoints_v3; OUT=../public/model-v3; LOG=gym-v3.log
      EXTRA=(--n_experts 4 --mix dialogue=0.4,story=0.4,dailydialog=0.13,refusal=0.07) ;;
  *) echo "GYM must be v2 or v3"; exit 1 ;;
esac
MODEL=(--data "$DATA" --ckpt "$CKPT" --schedule wsd
       --d_model 256 --n_layers 8 --n_heads 8 --ctx 512 --bs 32 --lr 1.5e-3 --warmup 500 "${EXTRA[@]}")

pid() { pgrep -f "train.py --data $DATA " | head -1 || true; }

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
    python3 export.py --ckpt "$CKPT/release.pt" --data "$DATA" --out "$OUT"
    [ "$was_running" = yes ] && "$0" start
    ;;
  *)
    echo "usage: $0 start|status|stop|release [cooldown-steps]"; exit 1 ;;
esac
