#!/bin/bash
# DyaPlex-full run 2: tokenizer (lower LR, keep best) on GPU 3, then the motion tower on GPU 4. nice 10, 6 loader workers.
cd /data/akshaj/dyaplex-full
PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python
CUDA_VISIBLE_DEVICES=3 nice -n 10 $PY tokenizer_full.py > tokenizer_full2.log 2>&1 || { echo "tokenizer failed"; exit 1; }
CUDA_VISIBLE_DEVICES=4 nice -n 10 $PY motion_full.py 60000 > motion_full2.log 2>&1 || { echo "motion failed"; exit 1; }
echo done > FULL2_DONE
