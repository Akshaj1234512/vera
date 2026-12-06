#!/bin/bash
# Kian-only suite (fixed rest face): train 7 variants, score each with the stand-in judge AND R3, summarize.
cd /data/akshaj/g-adapter
PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python
C="--rest --robots v6 --steps 3000"
declare -A FLAGS=( [K-base]="" [K-nolook]="--no-ahead" [K-abs]="--abs" [K-imit]="--lam-m 0" [K-free]="--lam-d 0.05"
                   [K-R3]="" [K-R3free]="--lam-d 0.05" )
declare -A CRIT=( [K-base]=critic2 [K-nolook]=critic2 [K-abs]=critic2 [K-imit]=critic2 [K-free]=critic2 [K-R3]=r3 [K-R3free]=r3 )
declare -A GPU=( [K-base]=4 [K-nolook]=4 [K-abs]=5 [K-imit]=5 [K-free]=6 [K-R3]=6 [K-R3free]=7 )
for v in "${!FLAGS[@]}"; do
  ( CUDA_VISIBLE_DEVICES=${GPU[$v]} $PY adapter.py both --tag $v --critic ${CRIT[$v]} --judge judge2 ${FLAGS[$v]} $C > $v.log 2>&1
    cp adapter_$v.pt "adapter_$v@R3.pt"
    CUDA_VISIBLE_DEVICES=${GPU[$v]} $PY adapter.py eval --tag "$v@R3" --critic ${CRIT[$v]} --judge r3 ${FLAGS[$v]} $C > "eval_$v@R3.log" 2>&1 ) &
done
wait
{ echo "Kian-only suite (fixed rest face). Held-out Kian layouts: full, no-neck, no-brows, no-brows-no-neck."
  echo "B0 = DyaPlex-lite -> Kian's 11 actuators (no G); B1 = B0 + smoothing; G = the variant. Higher = closer to intended meaning."
  printf "%-10s | %-44s | %-44s\n" variant "stand-in judge (held-out)" "R3 human-perception judge (held-out)"
  for v in K-base K-nolook K-abs K-imit K-free K-R3 K-R3free; do
    printf "%-10s | %-44s | %-44s\n" $v "$(grep 'held-out Kian' results_$v.txt 2>/dev/null | sed 's/held-out Kian layouts only: //')" \
                                         "$(grep 'held-out Kian' "results_$v@R3.txt" 2>/dev/null | sed 's/held-out Kian layouts only: //')"
  done; } > SUMMARY_KIAN.txt
echo done > KIAN_DONE
