#!/usr/bin/env bash
# On jlian2: train the real DyaPlex pilots on cached PersonaPlex-7B speech states, one after another on GPU 0.
#   pilot-head-face           head-face-v1 (neck/head joints only + FAU/jaw; no arms or torso), speech + partner
#   pilot-face                face-v1 (the original layout, neutral neck), speech + partner
#   pilot-head-face-blind     head-face-v1 without speech cross-attention (speech-blind control)
#   pilot-head-face-nopartner head-face-v1 without the partner's motion codes
# Same seed, batch, steps and validation clock for every arm. Prerequisites (see VERA_FACE_HANDOFF.md):
# state-cache-real from `dyaplex cache-speech` and face-tokens-expanded from `dyaplex tokenize --face-only`.
# If missing, this script trains the neck/head codec (runs/dyaplex-laptop/codecs/head.pt) on every prepared
# training participant and builds head-face-tokens-expanded.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/vera_face_env.sh
R=${R:-runs/vera-face-20261202-jlian2}
P=$R/cohort-expanded-presession
C=$R/state-cache-real
STEPS=${STEPS:-4000}
export HF_HUB_OFFLINE=1 VERA_GPU_REQUIRED_FREE_MIB=${VERA_GPU_REQUIRED_FREE_MIB:-8000}
CODECS=runs/dyaplex-laptop/codecs

if [[ ! -f $CODECS/head.pt || -f $CODECS/head_last.pt && $(tail -1 $CODECS/head_history.jsonl | grep -c '"iter": 6000') == 0 ]]; then
    bash scripts/gpu/physical0.sh .venv-gpu/bin/python -m dyaplex train-codec --prepared data/dyaplex-laptop/prepared \
        --part head --out "$CODECS" --iters 6000 --batch 256 --eval-every 500 --device cuda 2>&1 | grep -v '^|\|^+' \
        | tee -a "$R/head-codec.log"
fi
if [[ ! -f $R/head-face-tokens-expanded/tokens.json ]]; then
    .venv-gpu/bin/python -m dyaplex tokenize --face-only --layout head-face-v1 --device cpu --prepared "$P" \
        --codecs "$CODECS" --out "$R/head-face-tokens-expanded" > "$R/head-face-tokenize.log"
fi

train() {  # name layout tokens ablation
    local out=$R/$1
    if [[ -f $out/tower_$(printf %06d "$STEPS").pt ]]; then echo "skip $1 (done)"; return; fi
    bash scripts/gpu/physical0.sh .venv-gpu/bin/python -m dyaplex train-tower --config face-pilot \
        --motion-layout "$2" --device cuda --prepared "$P" --tokens "$3" --speech-cache "$C" --ablation "$4" \
        --out "$out" --micro-batch 8 --batch-size 32 --iterations "$STEPS" --val-every 250 --val-windows 64 \
        --ckpt-every 250 --log-every 50 --seed 0 2>&1 | grep '^{\|^Restored' | tee -a "$out.log"
}

train pilot-head-face head-face-v1 "$R/head-face-tokens-expanded" none
train pilot-face face-v1 "$R/face-tokens-expanded" none
train pilot-head-face-blind head-face-v1 "$R/head-face-tokens-expanded" no_cross_attn
train pilot-head-face-nopartner head-face-v1 "$R/head-face-tokens-expanded" no_partner
echo ALL DONE
