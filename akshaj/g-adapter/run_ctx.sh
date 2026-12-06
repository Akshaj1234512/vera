#!/bin/bash
cd /data/akshaj/g-adapter
PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python
C="--rest --robots v6 --steps 3000 --critic critic2+r3 --lam-d 0.05"
declare -A FL=( [K-ctx]="--ctx" [K-combo-cal]="--calib" [K-ctx-cal]="--ctx --calib" )
declare -A GPU=( [K-ctx]=5 [K-combo-cal]=6 [K-ctx-cal]=7 )
for v in "${!FL[@]}"; do
  ( CUDA_VISIBLE_DEVICES=${GPU[$v]} $PY adapter.py both --tag $v --judge judge2 ${FL[$v]} $C > $v.log 2>&1
    cp adapter_$v.pt "adapter_$v@R3.pt"
    CUDA_VISIBLE_DEVICES=${GPU[$v]} $PY adapter.py eval --tag "$v@R3" --judge r3 ${FL[$v]} $C > "eval_$v@R3.log" 2>&1 ) &
done
wait
echo done > CTX_DONE
