#!/bin/bash
# Train and evaluate adapter versions v1-v4, then summarize. Runs unattended.
cd /data/akshaj/g-adapter
PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python
waitfile() { until [ -f "$1" ]; do sleep 20; done; }
CUDA_VISIBLE_DEVICES=4 $PY adapter.py train --tag v1 --rest --critic critic --judge judge --robots v0 --steps 3000 > v1.log 2>&1 &
waitfile r_critic2.pt; waitfile r_judge2.pt
CUDA_VISIBLE_DEVICES=4 $PY adapter.py train --tag v2 --rest --critic critic2 --judge judge2 --robots v0 --steps 3000 > v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 $PY adapter.py train --tag v3 --rest --critic critic2 --judge judge2 --robots v3 --steps 3000 > v3.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 $PY adapter.py train --tag v4 --rest --critic critic2 --judge judge2 --robots v3 --lam-d 0.05 --steps 3000 > v4.log 2>&1 &
wait
waitfile probes.pt
CUDA_VISIBLE_DEVICES=4 $PY sensitivity.py critic judge critic2 judge2 > sensitivity.txt 2>&1
CUDA_VISIBLE_DEVICES=4 $PY adapter.py eval --tag v1 --rest --critic critic --judge judge2 > eval_v1.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 $PY adapter.py eval --tag v2 --rest --critic critic2 --judge judge2 > eval_v2.log 2>&1 &
CUDA_VISIBLE_DEVICES=6 $PY adapter.py eval --tag v3 --rest --critic critic2 --judge judge2 > eval_v3.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 $PY adapter.py eval --tag v4 --rest --critic critic2 --judge judge2 > eval_v4.log 2>&1 &
wait
{ echo "=== observer sensitivity (lower = notices the missing region more)"; grep -v -i warn sensitivity.txt
  echo; echo "=== cue detectors"; grep "^step" probes.log | tail -n 1
  for v in v1 v2 v3 v4; do echo; cat results_$v.txt 2>/dev/null || { echo "[$v] FAILED"; grep -v -i warn eval_$v.log $v.log | tail -n 5; }; done; } > SUMMARY.txt
echo done > ALL_DONE
