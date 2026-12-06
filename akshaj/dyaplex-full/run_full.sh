#!/bin/bash
# Full-data DyaPlex-lite: wait for packing, train tokenizer, then the larger motion tower.
cd /data/akshaj/dyaplex-full
PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python
until grep -q "streams; hours" prep.log 2>/dev/null; do sleep 30; if grep -q Traceback prep.log; then echo "prep failed"; exit 1; fi; done
CUDA_VISIBLE_DEVICES=3 nice -n 10 $PY tokenizer_full.py > tokenizer_full.log 2>&1 || { echo "tokenizer failed"; exit 1; }
CUDA_VISIBLE_DEVICES=4 nice -n 10 $PY motion_full.py 60000 > motion_full.log 2>&1 || { echo "motion failed"; exit 1; }
echo done > FULL_DONE
