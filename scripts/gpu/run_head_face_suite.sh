#!/usr/bin/env bash
# On jlian2: run the frozen held-out suite (6 roles, CPU replay) on each DyaPlex pilot from
# train_head_face_pilots.sh as soon as its tower finishes, then compose the A2F + DyaPlex-head arm and audit every
# neck-and-up channel group against the observed human (heldout-observed-full).
#   heldout-pilot-<name>             DyaPlex pilot, best validation checkpoint, matched partner, cached speech
#   heldout-a2f+dyaplex-head         A2F CPU paced for jaw, lips, corners, cheeks; pilot-head-face for neck, eyes,
#                                    brows, lids, nose, chin (groups fixed before any result: A2F moves the latter <= 5 %)
set -euo pipefail
cd "$(dirname "$0")/../.."
R=${R:-runs/vera-face-20261202-jlian2}
STEPS=${STEPS:-4000}
SUITE=(--suite examples/vera-face-suite-jlian2.json --prepared "$R/cohort-expanded-presession"
       --audio-root data/seamless-motion/vera-face-20261202 --hold 1.25)

suite() {  # pilot tokens
    local tower=$R/$1 out=$R/heldout-$1
    while [[ ! -f $tower/tower_$(printf %06d "$STEPS").pt ]]; do sleep 60; done
    if [[ -f $out/per-role.json ]]; then echo "skip $out (done)"; return; fi
    .venv-gpu/bin/python scripts/vera_face_suite.py --path dyaplex --speech-mode face-pilot --tower "$tower/best.pt" \
        --tokens "$2" --codecs runs/dyaplex-laptop/codecs --speech-cache "$R/state-cache-real" "${SUITE[@]}" \
        --out "$out" > "$out.log" 2>&1
    echo "done $out"
}

suite pilot-head-face "$R/head-face-tokens-expanded"
suite pilot-face "$R/face-tokens-expanded"
suite pilot-head-face-blind "$R/head-face-tokens-expanded"
suite pilot-head-face-nopartner "$R/head-face-tokens-expanded"

.venv-gpu/bin/python scripts/vera_compose_arm.py --base "$R/heldout-cpu-paced" --take "$R/heldout-pilot-head-face" \
    --groups neck,eyes,brows,lids,nose,chin --out "$R/heldout-a2f+dyaplex-head"

ARMS=("$R/heldout-observed-full" "$R/heldout-cpu-paced" "$R/heldout-a2f-gaze" "$R/heldout-speech-blind-matched"
      "$R/heldout-pilot-face" "$R/heldout-pilot-head-face" "$R/heldout-pilot-head-face-blind"
      "$R/heldout-pilot-head-face-nopartner" "$R/heldout-a2f+dyaplex-head")
for phase in speaking listening all; do
    .venv-gpu/bin/python scripts/vera_face_audit.py --prepared "$R/cohort-expanded-presession" \
        --reference "$R/heldout-observed-full" --out "$R/final-face-audit.json" --phase "$phase" "${ARMS[@]}" \
        | tee "$R/final-face-audit-$phase.txt"
done
echo ALL DONE
