#!/usr/bin/env bash
# Train both models, restarting after a crash (e.g. GPU out of memory when other apps grab VRAM).
# train.py resumes from runs/<model>/last.pt, so a restart loses at most one epoch.
PY=${PY:-python}
train() {
  for try in 1 2 3 4 5 6; do
    "$PY" -u train.py "$@" && return 0
    echo "train.py $* crashed (try $try), restarting in 20 s"; sleep 20
  done
  return 1
}
train --model nafnet --epochs 150 --patience 25 >> train_nafnet.log 2>&1
train --model dncnn --epochs 60 --patience 15 >> train_dncnn.log 2>&1
