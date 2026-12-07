#!/usr/bin/env bash
# On jlian2, after expand_head_face_cohort.sh: run the frozen held-out suite on the large-cohort towers, compose
# A2F + large DyaPlex head, and audit every neck-and-up group for all final arms (same reference and rules as
# run_head_face_suite.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
R=${R:-runs/vera-face-20261202-jlian2}
STEPS=${STEPS:-8000}
SUITE=(--suite examples/vera-face-suite-jlian2.json --prepared "$R/cohort-large-presession"
       --audio-root data/seamless-motion/vera-face-20261202 --hold 1.25)

suite() {  # tower
    local tower=$R/$1 out=$R/heldout-$1
    while [[ ! -f $tower/tower_$(printf %06d "$STEPS").pt ]]; do sleep 60; done
    if [[ -f $out/per-role.json ]] && [[ $(grep -c '^{' "$out.log" 2>/dev/null || echo 0) == 6 ]]; then
        echo "skip $out (done)"; return
    fi
    .venv-gpu/bin/python scripts/vera_face_suite.py --path dyaplex --speech-mode face-pilot --tower "$tower/best.pt" \
        --tokens "$R/head-face-tokens-large" --codecs runs/dyaplex-laptop/codecs --speech-cache "$R/state-cache-large" \
        "${SUITE[@]}" --out "$out" > "$out.log" 2>&1
    echo "done $out"
}

suite large-head-face
suite large-head-face-blind
.venv-gpu/bin/python scripts/vera_compose_arm.py --base "$R/heldout-cpu-paced" --take "$R/heldout-large-head-face" \
    --groups neck,eyes,brows,lids,nose,chin --out "$R/heldout-a2f+large-head"

ARMS=("$R/heldout-observed-full" "$R/heldout-cpu-paced" "$R/heldout-a2f-gaze" "$R/heldout-pilot-face"
      "$R/heldout-pilot-head-face" "$R/heldout-pilot-head-face-blind" "$R/heldout-large-head-face"
      "$R/heldout-large-head-face-blind" "$R/heldout-a2f+dyaplex-head" "$R/heldout-a2f+large-head")
for phase in speaking listening all; do
    .venv-gpu/bin/python scripts/vera_face_audit.py --prepared "$R/cohort-expanded-presession" \
        --reference "$R/heldout-observed-full" --out "$R/final-face-audit-large.json" --phase "$phase" "${ARMS[@]}" \
        | tee "$R/final-face-audit-large-$phase.txt"
done
echo ALL DONE
