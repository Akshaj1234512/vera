#!/usr/bin/env bash
# On jlian2: grow the DyaPlex head-face pilot from 8 to every prepared training conversation, then retrain.
#
# The pilot cohort (cohort-expanded-presession) has 8 train, 3 val and 3 test conversations; the towers overfit it
# (validation CE turns up after ~2,000 steps). data/dyaplex-laptop/prepared already holds motion, VAD and words for
# 137 train and 23 val conversations; their 16 kHz audio is copied from the laptop to
# data/seamless-motion/dyaplex-laptop/ (same official audio as jlian2's copies, LSB-level resampler differences).
#
# Selection: every kept train/val pair, minus any pair sharing a session or a participant ID with the frozen test
# suite (S0062, S0589, S0896; P0092, P0093, P0742, P0743, P0977, P0999), plus the 3 frozen test pairs themselves
# (used only by the suite). Recordings already on jlian2 keep their original WAV. The same eSpeak pre-session voice,
# head codec, face codec, tower config, seed and batch as the pilots.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/vera_face_env.sh
R=${R:-runs/vera-face-20261202-jlian2}
PREP=data/dyaplex-laptop/prepared
OLD_AUDIO=data/seamless-motion/vera-face-20261202
NEW_AUDIO=data/seamless-motion/dyaplex-laptop
SEL=$R/cohort-large-selection.json
B=$R/cohort-large-causal
P=$R/cohort-large-presession
C=$R/state-cache-large
T=$R/head-face-tokens-large
TK=data/models/personaplex-tokenizers
VOICE=$R/presession-voice-espeak/voice-prompt.wav
GPU=.venv-gpu/bin/python
STEPS=${STEPS:-8000}
export HF_HUB_OFFLINE=1
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [[ ! -f $SEL ]]; then
    "$GPU" - "$PREP" "$OLD_AUDIO" "$NEW_AUDIO" "$SEL" <<'EOF'
import csv, hashlib, json, os, sys
from pathlib import Path
prep, old, new, out = map(Path, sys.argv[1:])
test_pairs = {"V00_S0062_I00000462", "V00_S0589_I00000309", "V00_S0896_I00000132"}
test_ids = {"P0092", "P0093", "P0742", "P0743", "P0977", "P0999"}
test_sessions = {p.split("_")[1] for p in test_pairs}
rows = [r for r in csv.DictReader((prep / "manifest.csv").open()) if r["kept"] == "True"]
pairs = []
for r in rows:
    ids = {r["a"].split("_")[-1], r["b"].split("_")[-1]}
    if r["pair"] in test_pairs or (r["split"] in ("train", "val") and not ids & test_ids
                                   and r["pair"].split("_")[1] not in test_sessions):
        pairs.append({"pair": r["pair"], "split": r["split"], "participants": [r["a"], r["b"]]})
for item in pairs:  # one audio root: keep jlian2's original WAV where it exists
    for fid in item["participants"]:
        dst = new / fid / "audio-16k.wav"
        src = old / fid / "audio-16k.wav"
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(os.path.relpath(src.resolve(), dst.parent))
        elif not dst.exists():
            raise SystemExit(f"missing audio for {fid}")
digest = hashlib.sha256((prep / "manifest.csv").read_bytes()).hexdigest()
out.write_text(json.dumps({"source_manifest_sha256": digest, "rule": "kept train/val pairs without a test session or "
                           "test participant ID, plus the three frozen test pairs", "pairs": pairs}, indent=1) + "\n")
print({s: sum(p["split"] == s for p in pairs) for s in ("train", "val", "test")})
EOF
fi
if [[ ! -f $B/cohort.json ]]; then
    log "cohort view"
    "$GPU" -c 'from pathlib import Path; from sys import argv; from dyaplex.face_data import cohort; cohort(*map(Path,argv[1:]))' \
        "$PREP" "$SEL" "$NEW_AUDIO" "$B" > /dev/null
fi
# GPU 0 is shared with train_head_face_pilots.sh; physical0.sh refuses a busy GPU, so wait for it to finish.
while pgrep -f train_head_face_pilots.sh > /dev/null; do sleep 60; done
if [[ ! -f $P/voice-view.json ]]; then   # streams are an input of the pre-session view; skip once it exists
    log "streams (Mimi codes + inner-monologue text)"
    VERA_GPU_REQUIRED_FREE_MIB=8000 bash scripts/gpu/physical0.sh "$GPU" -m dyaplex build-streams --prepared "$B" \
        --mode real --device cuda --tokenizer-dir "$TK" 2>&1 | { grep -v '^|\|^+' || true; } | tail -3
fi
if [[ ! -f $P/voice-view.json ]]; then
    log "pre-session voice"
    VERA_GPU_REQUIRED_FREE_MIB=8000 bash scripts/gpu/physical0.sh "$GPU" -m dyaplex.voice_prompt --prepared "$B" --voice "$VOICE" \
        --voice-source 'Locally synthesized eSpeak 1.48.15 en-us preset; independent of all recordings' \
        --out "$P" --device cuda --tokenizer-dir "$TK" 2>&1 | { grep -v '^|\|^+' || true; } | tail -3
fi
if [[ ! -f $C/index.json ]]; then
    log "speech states"
    "$GPU" -m dyaplex cache-speech --prepared "$P" --config face-pilot --max-gib 80 --device cpu \
        --splits train val test --plan-only --out "$C.plan" > "$R/state-cache-large-plan.json"
    bash scripts/gpu/physical0.sh "$GPU" -m dyaplex cache-speech --config face-pilot --device cuda --prepared "$P" \
        --splits train val test --max-gib 80 --out "$C" $( [[ -d $C ]] && echo --resume ) 2>&1 \
        | { grep -v '^|\|^+' || true; } | tail -3
fi
if [[ ! -f $T/tokens.json ]]; then
    log "head-face tokens"
    "$GPU" -m dyaplex tokenize --face-only --layout head-face-v1 --device cpu --prepared "$P" \
        --codecs runs/dyaplex-laptop/codecs --out "$T" > "$R/head-face-tokenize-large.log"
fi
train() {  # name ablation
    local out=$R/$1
    if [[ -f $out/tower_$(printf %06d "$STEPS").pt ]]; then log "skip $1 (done)"; return; fi
    log "tower $1"
    VERA_GPU_REQUIRED_FREE_MIB=8000 bash scripts/gpu/physical0.sh "$GPU" -m dyaplex train-tower --config face-pilot --motion-layout head-face-v1 \
        --device cuda --prepared "$P" --tokens "$T" --speech-cache "$C" --ablation "$2" --out "$out" \
        --micro-batch 8 --batch-size 32 --iterations "$STEPS" --val-every 500 --val-windows 256 --ckpt-every 500 \
        --log-every 100 --seed 0 2>&1 | { grep '^{\|^Restored' || true; } >> "$out.log"
}
train large-head-face none
train large-head-face-blind no_cross_attn
log "ALL DONE"
