#!/bin/bash
cd /data/akshaj/g-adapter; PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python
C="--rest --robots v6 --critic critic2+r3 --lam-d 0.05"
for spec in "K-ctx:--ctx" "K-combo-cal:--calib" "K-ctx-cal:--ctx --calib"; do v=${spec%%:*}; f=${spec#*:}
  CUDA_VISIBLE_DEVICES=5 $PY adapter.py eval --tag $v --judge judge2 $f $C > eval_$v.log 2>&1
done
echo done > CTX_DONE
