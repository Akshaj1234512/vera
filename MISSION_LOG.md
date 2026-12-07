# Mission log: bring every branch's improvements into `rishabh-dyaplex` and re-run with them

Running log of the December 2026 mission on `rishabh-dyaplex`. The README has the summary; this file keeps
everything, in order: what was asked, what was done, the commands, the numbers and the files touched.

Machines: the laptop (Apple M4, 16 GB) runs code, tests, MuJoCo and renders and is the only place that commits.
jlian2 (`ssh jiachen`, user `rthakur`, 2x RTX 3090 Ti, `~/vera` with no git remote) runs GPU jobs. Lexi is not used.
Code goes laptop → jlian2 with `rsync -ac` (code only: no data, runs, venvs, models, caches, meshes or media).
Results come back as small JSON/NPZ/MP4 files.

## Requests and rules (from the user, in order)

1. Scan every branch, bring everything that improves the work into `rishabh-dyaplex` without merges, without
   touching any other branch and without new branches; re-run the experiments with it; update the README at the end.
   The trigger: "in the videos the neck and lips don't move".
2. PersonaPlex-7B may be downloaded and jlian2 used for it. The user logs in to Hugging Face on jlian2 themself;
   the token is never handled by Claude.
3. Code may be copied laptop → jlian2 without asking each time.
4. Nothing below the neck: no arms, hands, legs or torso. Only the neck, the head and the face.
5. The final tests must cover everything from the neck up: neck, eyes, brows, lids, lips, jaw, cheeks, nose, chin.
6. Log everything here; summarize in the README at the end.

## 1. Branch survey and imports (laptop)

All remote branches were compared with `rishabh-dyaplex`. Imported with `git checkout <branch> -- <path>` or
`git apply` (no merges, other branches untouched):

| From | What | Where |
| --- | --- | --- |
| `origin/simulation` | Kian's VERA head v3: `head.xml`, scanned face skin, mouth, build tools (~47 MB) | `simulation/` |
| `origin/richard/social-planner` + `richard/readme-paths` (8ca41ca) | Slow-channel planner (fast lips stream, G plans the social channels), cue probe | `richard/` |
| `origin/akshaj/robot-face-learning` | Kian g-adapter, substitution study, smooth teacher, lip-sync fixes, DyaPlex-lite/full scripts, `play_on_kian.py` | `akshaj/` |
| `origin/richard/speech-section` | Demo site | `demo-site/` |
| fast-replan commit 762758f | `gr-replay --replan-ms/--ensemble/--direct` (ACT-style temporal ensembling) | `speech_ai/gr_cli.py`, `speech_ai/gr_runtime.py` |

Findings from the survey:
- Samhita's rig is unchanged on every branch. Its skin limits the lips to ~2 mm of opening (a 20° jaw changes the
  gap by 0.28 mm), which is why lips look frozen.
- The "better sim head" is Kian's v3. Measured lip gap vs jaw: 0.05 rad → 4.2 mm, 0.10 → 8.2, 0.20 → 16.0,
  0.30 → 23.2, 0.45 → 32.9 mm (~80 mm/rad, human-like). It has 11 actuators: neck yaw/pitch, jaw, eyelids, eyes, brows.
- Neck: A2F's neck is a random Ornstein-Uhlenbeck drift with human variance (`nvidia-audio2face-audio2emotion/vera.py`
  `Head`), not conversation-driven. DyaPlex face-v1 holds the head neutral. Those two explain "the neck doesn't move
  right".

Fix after import: `richard/social-planner/planner.py` defaulted to `$RISHABH_CODE`; it now defaults to the repo root.

Tests after the imports: 68 repo + 28 NVIDIA tests pass.

## 2. G/R retrain on the laptop

`gr-train` on `data/gr-real/dev` (51,888 trials) reproduced the published held-out numbers exactly:
g_refined 0.46099, upper bound 0.45098, hold 0.32046, R cross-entropy 0.9245, 77.24 % agreement over 9,816 trials.
Checkpoints: `runs/gr-real/selected/{g.pt,r.pt,g-imitation.pt}`.

## 3. Richard's social planner on real data (first real run)

```
richard/social-planner/train.py data/gr-real/dev/manifest.json --observer runs/gr-real/selected/r.pt --out runs/social-planner/slow-g
richard/social-planner/evaluate.py data/gr-real/test/manifest.json --observer runs/gr-real/selected/r.pt \
  --g runs/gr-real/selected/g.pt --slow-g runs/social-planner/slow-g/g-slow.pt --out runs/social-planner/heldout-eval.json
```

Held-out people (11,096 trials); expressiveness is the 5–95 % range per channel group:

| policy | P(intent) | top-1 | jaw | mouth | neck | lids | brows | smoothness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| retarget upper bound | 0.451 | 0.644 | 11.6 | 6.57 | 17.5 | 11.41 | 10.46 | 0.0138 |
| streaming retarget | 0.445 | 0.639 | 11.7 | 6.58 | 17.4 | 11.48 | 10.51 | 0.0127 |
| hold | 0.320 | 0.617 | 12.5 | 6.61 | 16.8 | 11.80 | 10.80 | 0.0006 |
| G | 0.461 | 0.635 | 8.6 | 5.58 | 17.0 | 6.77 | 8.96 | 0.0843 |
| G split (fast channels stream) | 0.418 | 0.646 | 11.7 | 6.34 | 17.0 | 6.77 | 8.96 | 0.0598 |
| G-slow split (retrained) | 0.433 | 0.647 | 11.7 | 6.17 | 17.5 | 6.07 | 10.28 | 0.0724 |

The split brings jaw and mouth range back to the human level at a small cost in R's P(intent).

## 4. Kian head support (laptop)

- `speech_ai/kian.py`: Samhita-27 → Kian-11 mapping (from Akshaj's `play_on_kian.py`: neck pitch and eye pitch
  negated, brows and lids rescaled, jaw 1:1), MuJoCo stepping, a still camera at the front camera with 1.6x zoom
  (so neck motion shows against the background), label overlay hook.
- `scripts/render_kian.py LABEL=RUN ... [--samhita]`: renders runs side by side on Kian (optionally the first on
  Samhita too) with audio, and writes realized motion ranges to a JSON next to the MP4.
- Same A2F commands, held-out role P0093, 20–24 s: Samhita lip opening 1.6 mm vs Kian ~14 mm.

## 5. PersonaPlex-7B on jlian2

- The user logged in on jlian2 (`huggingface-cli whoami` → RishbobT). `HF_HOME` is moved by `scripts/vera_face_env.sh`,
  so the download used `HF_TOKEN_PATH=~/.cache/huggingface/token` (no token handled). Cache dir is `drwx------`.
- `scripts/acquire_vera_face.py personaplex --lm-only`: 16,742,874,000 bytes, SHA-256
  `db1290db…c0e2f4` at revision `fdaf4090…`, matching the pin.
- `dyaplex.verify_face_speech` (S0050 pair): real LM teacher-forced vs incremental relative L2 0.0123 (limit 0.03);
  Mimi batch vs incremental codes equal; 8.37 B parameters bf16, 17.6 GB peak.
- `dyaplex cache-speech --config face-pilot` over train/val/test of `cohort-expanded-presession` (28 participants):
  done in ~2.6 min, 1,242 chunks (`state-cache-real/`).

## 6. Neck audit of the existing held-out arms (jlian2)

New: `scripts/vera_face_suite.py --path observed-head-face` adds each person's recorded neck × head rotation (SMPL-H
joints 12, 15, centered on their whole-session posture) to the observed FAU proxy; `phase_metrics` now also reports
neck range, neck speed and correlation of the robot's neck with the person's head. `scripts/vera_neck_audit.py`
recomputes those on finished arms. Conversation means over the 6 frozen held-out roles (speaking phase):

| arm | neck yaw range | neck pitch range | r with human yaw | r with human pitch | jaw r with human jaw |
| --- | --- | --- | --- | --- | --- |
| observed human + head (new) | 10.1° | 11.7° | 0.89 | 0.84 | 0.90 |
| observed face only (old reference) | 0.0° | 0.0° | – | 0.01 | 0.90 |
| A2F CPU paced | 16.0° | 10.3° | −0.18 | 0.13 | 0.48 |
| A2F + gaze cues | 10.6° | 7.6° | −0.14 | −0.01 | 0.48 |
| A2F + listener pause | 15.7° | 10.2° | −0.18 | 0.12 | 0.48 |
| loudness lips | 0.0° | 0.0° | – | −0.02 | 0.14 |
| DyaPlex speech-blind (face-v1) | 0.0° | 0.0° | – | −0.02 | −0.07 |

A2F's neck moves as much as a person's but is uncorrelated with what the person's head does; every other arm holds
the head still. Renders: `demos/kian/heldout_arms_on_kian.mp4`, `demos/kian/human_head_vs_a2f_on_kian.mp4`,
`demos/kian/a2f_samhita_vs_kian.mp4`.

## 7. G/R replays on a held-out stream (laptop)

Stream `data/seamless-motion/naturalistic-test/V00_S0557_I00000495_P0043` (126 s). Commanded motion vs the projected
human (same stream):

| arm | neck yaw range | pitch range | r yaw | r pitch | jaw range | r jaw | neck speed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| projected human | 15.7° | 10.1° | 1.00 | 1.00 | 7.7° | 1.00 | 4.4°/s |
| G, 500 ms plans | 21.2° | 12.0° | 0.26 | 0.19 | 1.0° | 0.19 | 19.5°/s |
| G fast-replan (50 ms, mouth direct, ensemble 0.3) | 10.6° | 5.0° | 0.05 | 0.63 | 7.7° | 1.00 | 4.1°/s |

Fast-replan fixes G's flat jaw and jittery neck (19.5 → 4.1°/s). Render: `demos/kian/gr_fast_replan_on_kian.mp4`.

Correction (2026-12-06, later): `--direct mouth` makes the jaw and mouth channels bypass G and follow the replayed
stream, which here is the person's own recorded motion. The fast-replan jaw r = 1.00 is therefore copied, not
predicted; only the neck fix (19.5 → 4.1°/s, smoother plans) is G's own. G is a retarget layer: its input M_h is the
last 500 ms of human face motion, so in a replay it follows the recorded person, and live it would follow a motion
model such as DyaPlex. See the final audit section for G without the copied mouth.

## 8. DyaPlex with a head (in progress)

- New layout `head-face-v1` = neck/head codes + the face-v1 FAU/jaw codes. First version used the `upper` codec
  (13 joints, arms included); after rule 4 it was replaced by a `head` part: only neck (12) and head (15) rotations,
  12 numbers per 25 fps frame, a 2-stage causal RVQ that reuses the upper code band (vocabulary and the reference
  layout unchanged). The arm-based run was stopped and moved to `old-upper-codes/`.
- Code: `dyaplex/config.py` (head part), `prepare.py` (`load_part`, head norm), `layout.py` (`HEAD_FACE`,
  `frame_valid`), `face_data.py` (`tokenize --layout head-face-v1`), `tower_data.py`, `train_tower.py`
  (`--motion-layout`), `generate.py`, `infer.py`, `rig.py` (`head_channels`, `observed_head_deg`), `__main__.py`.
  Tests: `tests/test_head_face.py` (6). All 74 repo tests pass.
- `scripts/gpu/train_head_face_pilots.sh`: head codec (6,000 steps on all prepared training participants), head-face
  tokens, then four towers on cached PersonaPlex states with the same seed and budget (4,000 steps, batch 32):
  head-face, face-only, head-face speech-blind, head-face no-partner.
- Early sign (arm-based head-face run, before it was stopped): train CE 6.9 → 5.5 by step 1,300 but validation stayed
  ~7.0 (uniform is 6.93). The earlier face-v1 speech-blind tower also stayed at ~6.91. With 8 training
  conversations the tower memorizes and does not generalize to new people; more conversations are needed.

## Log

### 2026-12-06: requests 4–6, head part narrowed to neck/head + gaze, full-face audit

- Rule 4 (nothing below the neck): the `upper` codec (13 joints incl. arms) was replaced by the `head` part.
- Rule 5 (everything neck-up): DyaPlex had no eye gaze. `scripts/vera_add_gaze_part.py` writes
  `parts/gaze/<id>.npy` (the G/R teacher's gaze_yaw/pitch, 30 Hz → 25 fps with DyaPlex's resampler) for 363 of 382
  prepared participants (19 have no teacher; all 28 cohort participants covered; 90 % valid frames). The `head` part is
  now neck 6D + head 6D + gaze 2 = 14 numbers; its validity is body & face tracking. Head codec: 6,000 steps, batch 256,
  on every prepared training participant with gaze (`runs/dyaplex-laptop/codecs/head.pt`; the 12-dim version without
  gaze is in `old-head-no-gaze/`).
- Observed-human reference now carries head and gaze: `heldout-observed-full` (`--path observed-head-face`).
- New `scripts/vera_face_audit.py`: per channel group (neck, eyes, brows, lids, jaw, lips, corners, cheeks, nose, chin),
  % of joint range used (5–95 %) and correlation with the observed human on the shared session clock.

Existing arms, conversation means over the 6 held-out roles. Cell = robot % (human %) and r with the person.

Speaking:

| arm | neck | eyes | brows | lids | jaw | lips | corners | cheeks | nose | chin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| observed human (full) | 18 (18) 1.00 | 28 (28) 1.00 | 41 (41) 1.00 | 75 (75) 1.00 | 52 (52) 1.00 | 55 (55) 1.00 | 51 (51) 1.00 | 47 (47) 1.00 | 31 (31) 1.00 | 43 (43) 1.00 |
| observed face only (old) | 0 – | 0 – | 41 1.00 | 75 1.00 | 52 1.00 | 55 1.00 | 51 1.00 | 47 1.00 | 31 1.00 | 43 1.00 |
| A2F CPU paced | 21 0.03 | 8 0.02 | 5 −0.04 | 26 0.20 | 48 0.49 | 42 0.24 | 45 0.28 | 31 0.03 | 1 0.01 | 0 – |
| A2F + gaze cues | 8 −0.08 | 21 0.11 | 5 −0.04 | 26 0.20 | 48 0.49 | 42 0.24 | 45 0.28 | 31 0.03 | 1 0.01 | 0 – |
| loudness lips | 0 – | 0 – | 0 – | 0 – | 72 0.19 | 24 0.03 | 0 – | 0 – | 0 – | 0 – |
| DyaPlex speech-blind face-v1 | 0 – | 0 – | 30 −0.02 | 63 0.03 | 19 −0.06 | 41 −0.04 | 37 −0.07 | 40 0.07 | 22 0.08 | 27 0.15 |

Listening: A2F jaw 16 % (human 30 %), r 0.24; brows 5 % (32 %); DyaPlex speech-blind moves brows/lids/lips/cheeks at
human-like amounts with r ≈ 0. Full numbers: `runs/vera-face-jlian2/face-audit-existing.json`.

Reading: no existing arm moves the whole face. A2F covers the mouth, A2F with gaze cues adds the eyes, DyaPlex covers
brows/lids/cheeks/nose/chin without timing, and only the observed human has a neck that means something.

### 2026-12-06: Kian full-face head (`simulation/head_full.xml`)

Why: Kian's head (`simulation/head.xml`) has 11 actuators (neck yaw/pitch, jaw, lids, eyes, brows). The 16 other
Samhita channels (neck roll, lips, mouth corners, cheeks, nose, chin) were dropped on Kian, so no video could show them.
Samhita shows them but its skin barely moves (lips ~2 mm).

- New `simulation/tools/add_face_bones.py` (read-only on head.xml and the scan skins) writes `head_full.xml`,
  `assets/scan_face_full.skn`, `assets/scan_mouth_full.skn`:
  - 15 skin bones, one slide joint each, named, signed and ranged exactly as Samhita's channels (metres):
    upper lip (centre, left, right), mouth corners, cheeks, nostrils (ala), nose sides, under the head bone; lower lip
    (centre, left, right) and chin under the jaw bone. Landmarks found on the scanned skin (e.g. upper lip
    [0.098, 0, −0.042], corner [0.083, ±0.025, −0.048], chin [0.084, 0, −0.079] in the head frame).
  - Each bone takes skin weight from its parent bone with a compact falloff (1 − d²/R²)², total weight per vertex
    unchanged; the inner-lip mesh (`scan_mouth`) gets the same bones so inner and outer lips stay together. Empty bones
    are dropped (MuJoCo rejects them).
  - `neck_roll` hinge about +x (same axis and sign as Samhita: + = left ear up), pivoting at the neck-pitch joint. A
    first try pivoted at the head centre and pulled the chin off the neck.
  - Face bones are light and stiff (5e-5 kg, kp 2, critically damped, ~24 Hz). The first version (2 g, ~4.5 Hz)
    overshot 2–2.5× when the neck turned; now a head step adds ≤15 % for one frame and a 0.3 rad / 1 Hz head sway moves
    the lips < 0.07 mm. Face step: 84 % in one 20 ms frame, no overshoot.
  - Check render: neutral, smile + cheeks, corners down, upper lip + nose wrinkle, jaw + lower lip, roll + flare all read
    correctly (`kian_full_face.png` in the scratchpad, not kept).
- `speech_ai/kian.py`: `Kian(full=True)` loads head_full.xml (built on first use by `ensure_full_model()`, since the
  skins are 6.7 MB of derived data), `from_samhita(q, channels, full=True)` → 27 targets (`FULL_ACTUATORS`): the
  11 old mappings plus neck_roll and the 15 face channels 1:1.
- `scripts/render_kian.py`: `--face full` (default) / `basic`; stats JSON adds neck roll and per-channel face ranges
  (mm). First check (S0896 P0977, 20–26 s): observed human chin 5.4 mm, nose 0.9–1.2 mm; A2F corners 2.9–4.3 mm, lower
  lip 4.1 mm, nose and chin ~0, neck 0.

### 2026-12-06: G/R on every neck-and-up group (held-out stream S0557 P0043, 126 s)

G's input is the last 500 ms of human face motion, so G is a retarget layer, not a speech-to-face model: replays
measure how well it carries a person's motion onto the robot. Reference = the projected human on the same stream.
New arm `g-fast-replan-nodirect` (50 ms re-plan, ensemble 0.3, no copied channels):
`python -m speech_ai gr-replay STREAM --g runs/gr-real/selected/g.pt --r ... --replan-ms 50 --ensemble 0.3 --direct none`.
Cell = robot % of joint range (human %) and r with the person. `runs/gr-replay-kian/neck-up-audit.json`.

| arm | neck | eyes | brows | lids | jaw | lips | corners | cheeks | nose | chin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G 500 ms plans | 25 (18) 0.22 | 29 (35) 0.08 | 38 (43) 0.22 | 15 (33) 0.00 | 4 (32) 0.19 | 35 (56) 0.29 | 30 (56) 0.18 | 37 (66) 0.29 | 19 (24) 0.03 | 78 (63) 0.16 |
| G fast-replan, mouth copied | 13 (18) 0.41 | 11 (35) 0.58 | 30 (43) 0.72 | 17 (33) 0.27 | copied | copied | copied | 11 (66) 0.85 | 5 (24) −0.01 | copied |
| G fast-replan, no copy | 13 (18) 0.39 | 9 (35) 0.62 | 25 (43) 0.77 | 15 (33) 0.32 | 7 (32) 0.50 | 31 (56) 0.83 | 31 (56) 0.45 | 9 (66) 0.76 | 5 (24) 0.03 | 19 (63) 0.88 |

Reading: re-planning every 50 ms makes G follow the person on most groups (lips 0.83, brows 0.77, chin 0.88, eyes 0.62)
but at about half the amplitude, and its jaw is nearly flat (7 % vs 32 %). Nose does not follow. Render on the
full-face Kian: `demos/kian/gr_on_kian_full_face.mp4` (real human | G 500 ms | G fast-replan, no copy; 62–70 s).

### 2026-12-06: tests

- New `tests/test_kian_full_face.py` (3): all 27 Samhita channels reach Kian (old 11 unchanged, 16 new 1:1); the
  full model tracks a lower-lip step without ringing; `vera_compose_arm` takes the named groups on the base clock.
- Repo tests: 77 pass (`.venv/bin/python -m unittest discover -s tests`).
- NVIDIA folder: 27 of 28 pass; the one error is `sounddevice` missing from the laptop venv
  (`test_device_rejects_invalid_right_padding...` imports it), not a code change here.

### 2026-12-06: DyaPlex head-face pilots (jlian2) and why the cohort is being grown

- `scripts/gpu/train_head_face_pilots.sh` (tmux `pilots`): head codec with gaze, 6,000 steps on 274 train / 46 val
  prepared participants, best held-out reconstruction 0.0071 (normalized MSE); head-face tokens for the 28-person
  cohort; then 4 towers × 4,000 steps on cached PersonaPlex-7B states.
- First tower (head-face, speech + partner): validation CE 6.905 (step 250) → 6.607 (step 2,000), then back up
  (6.698 at 2,500): it starts to memorize the 8 training conversations. `best.pt` keeps step 2,000. Uniform over a
  1,024-code band is 6.93.
- Smoke test of the suite on one pair (early checkpoint): DyaPlex now moves the neck (yaw 5–7°, pitch 10–23°;
  the person 11–16°), no range or velocity violations, ~80 s per pair on CPU.
- `scripts/gpu/run_head_face_suite.sh` (tmux `suite`): runs the frozen suite on each tower as it finishes, composes
  the A2F + DyaPlex-head arm (`scripts/vera_compose_arm.py`), then the neck-and-up audit for all arms.

Growing the cohort: the prepared data on jlian2 already has motion, VAD and words for 137 train and 23 val
conversations, but jlian2 has audio for only the 14 pilot conversations. The laptop has the audio for all of them
(the same official 16 kHz files: P0077 laptop vs jlian2 copy r = 0.9999999996, max difference one 16-bit step).
- Selection rule (fixed before any large-cohort result): every kept train/val pair without a frozen-test session
  (S0062, S0589, S0896) or test participant ID (P0092, P0093, P0742, P0743, P0977, P0999), plus the 3 frozen test
  pairs for the suite → 137 train + 23 val pairs. 320 WAVs, 2.17 GB, copied laptop → jlian2
  (`data/seamless-motion/dyaplex-laptop/`, ~1.3 MB/s). Recordings already on jlian2 keep their original WAV.
- `scripts/gpu/expand_head_face_cohort.sh` (waits for the pilots to free GPU 0): cohort view → `build-streams`
  (Mimi + inner-monologue text) → the same eSpeak pre-session voice → `cache-speech` (plan first, ≤ 80 GiB) →
  head-face tokens → towers `large-head-face` and its speech-blind control `large-head-face-blind`, 8,000 steps
  each, same seed/batch/config, validation on 256 windows of the 23 val conversations.

### 2026-12-06: first head-face result, and neck smoothing

Frozen suite (6 held-out roles) on `pilot-head-face/best.pt` (step 2,000), speaking phase, vs the observed person.
Two timing columns were added to `scripts/vera_face_audit.py`: commanded neck speed (deg/s, the person's in
brackets) and the suite's jaw-vs-own-voice correlation.

| arm | neck | eyes | brows | lids | jaw | lips | corners | cheeks | nose | chin | neck °/s | jaw~voice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| observed person | 18 (18) | 28 (28) | 41 (41) | 75 (75) | 52 (52) | 55 (55) | 51 (51) | 47 (47) | 31 (31) | 43 (43) | 12.6 | 0.27 |
| A2F CPU paced | 21, r 0.03 | 8, 0.02 | 5, −0.04 | 26, 0.20 | 48, 0.49 | 42, 0.24 | 45, 0.28 | 31, 0.03 | 1, 0.01 | 0 | 17.6 | 0.46 |
| DyaPlex speech-blind face-v1 | 0 | 0 | 30, −0.02 | 63, 0.03 | 19, −0.06 | 41, −0.04 | 37, −0.07 | 40, 0.07 | 22, 0.08 | 27, 0.15 | 0.0 | −0.13 |
| DyaPlex head-face (raw) | 23, 0.01 | 27, −0.02 | 30, 0.16 | 67, 0.06 | 41, 0.11 | 43, 0.04 | 45, 0.13 | 43, 0.13 | 20, −0.05 | 24, 0.02 | 33.4 | 0.15 |

Reading: the head-face tower is the first arm that moves every neck-and-up group by about a person's amount (neck
23 vs 18 %, eyes 27 vs 28 %, lids 67 vs 75 %). It is barely in step with this person (r ≤ 0.16) and its jaw follows
its own voice at 0.15 (A2F 0.46; the speech-blind control −0.13), and its neck is jittery: 33 °/s against 13.

Fix (decided from the trajectories, before re-scoring): `dyaplex.rig.smooth_head`, a causal one-pole low-pass on the
decoded head channels, 150 ms on the neck (the same constant as `speech_ai.gaze`'s smoother) and 50 ms on the eyes
(about one saccade). Offline on the raw trajectories (whole window): neck speed 26.2 → ~12 °/s (person 9.8) while
the 5–95 % range stays ~13° (person 13°); eyes were 72 °/s vs the person's 48 °/s. `infer` applies it and records
`head_smoothing_s` in its report. The unsmoothed run is kept as `heldout-pilot-head-face-raw`; the suite was re-run
into `heldout-pilot-head-face`. New test `HeadSmoothing` (causal, settles on a step, neck slower than eyes, removes
jitter).

### 2026-12-06: smoothed head-face result; large cohort started

- Re-run with `smooth_head` (same checkpoint, same seed, so the face codes are identical): neck 20 % of range
  (person 18 %), neck speed 33.4 → **14.8 °/s** (person 12.6), eyes 21 % (person 28 %); every face group unchanged.
- `pilot-face` (face-v1, no head) overfits faster: validation CE best 6.724 at step 1,500, 7.10 by 2,750.
- Audio upload done: 320 WAVs, 2.1 GB on jlian2. `expand_head_face_cohort.sh` (tmux `expand`) wrote
  `cohort-large-selection.json` (137 train, 23 val, 3 test pairs) and `cohort-large-causal/`: 326 recordings,
  19.1 h (the pilot cohort: 28 recordings). It then waits for GPU 0.

### 2026-12-06: final neck-and-up audit, pilot scale (8 training conversations)

`scripts/gpu/run_head_face_suite.sh` finished: frozen suite on all four pilots (best validation checkpoints), the
composed arm, and the audit. Files: `runs/neck-up-final/final-face-audit.json` and `final-face-audit-{speaking,
listening,all}.txt` (copied from jlian2). Conversation means over the 6 held-out roles, **speaking** phase.
Cell = % of joint range (the person's %) and r with the person.

| arm | neck | eyes | brows | lids | jaw | lips | corners | cheeks | nose | chin | neck °/s | jaw~voice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| observed person | 18 | 28 | 41 | 75 | 52 | 55 | 51 | 47 | 31 | 43 | 12.6 | 0.27 |
| A2F CPU paced | 21, 0.03 | 8, 0.02 | 5, −0.04 | 26, 0.20 | 48, **0.49** | 42, 0.24 | 45, 0.28 | 31, 0.03 | 1, 0.01 | 0 | 17.6 | **0.46** |
| A2F + gaze cues | 8, −0.08 | 21, 0.11 | 5, −0.04 | 26, 0.20 | 48, 0.49 | 42, 0.24 | 45, 0.28 | 31, 0.03 | 1, 0.01 | 0 | 2.9 | 0.46 |
| DyaPlex face-v1 pilot | 0 | 0 | 30, −0.06 | 73, 0.23 | 51, 0.03 | 47, 0.07 | 53, 0.27 | 41, 0.27 | 26, −0.02 | 27, 0.04 | 0 | 0.05 |
| DyaPlex head-face pilot | 20, 0.00 | 21, −0.01 | 30, 0.16 | 67, 0.06 | 41, 0.11 | 43, 0.04 | 45, 0.13 | 43, 0.13 | 20, −0.05 | 24, 0.02 | 14.8 | 0.15 |
| head-face, speech-blind | 15, 0.04 | 19, −0.03 | 26, 0.05 | 62, −0.07 | 36, 0.11 | 41, 0.07 | 38, −0.04 | 48, 0.03 | 33, −0.06 | 40, −0.02 | 8.8 | 0.09 |
| head-face, no partner | 19, −0.04 | 22, −0.14 | 32, 0.18 | 74, −0.07 | 43, 0.06 | 47, 0.00 | 53, −0.01 | 51, 0.18 | 31, −0.02 | 28, −0.07 | 13.2 | 0.21 |
| **A2F + DyaPlex head** | 20, 0.00 | 21, −0.01 | 30, 0.16 | 67, 0.06 | 48, **0.49** | 42, 0.24 | 45, 0.28 | 31, 0.03 | 20, −0.05 | 24, 0.02 | 14.8 | **0.46** |

Validation CE (uniform 6.93): head-face best 6.607 (step 2,000), speech-blind 6.41, face-v1 6.724 (step 1,500);
all turn up later. Reading:
- Only the composed **A2F + DyaPlex head** arm moves every neck-and-up group by about a person's amount and keeps
  A2F's speech-locked mouth (jaw r 0.49 with the person, 0.46 with its own voice) with a calm neck (14.8 °/s vs 12.6).
- At 8 training conversations DyaPlex does not use speech or the partner in a way this test can see: the
  speech-blind control has a lower validation CE, and the speech and partner ablations move the face the same
  amounts with r ≈ 0. The jaw follows the voice slightly more with speech (0.15 vs 0.09). Hence the large cohort.
- The face-v1 pilot (no head) moves the face like the head-face one but holds the neck and eyes still.

Final video (laptop render, full-face Kian, audio): `demos/kian/final_neck_up_on_kian.mp4` — person (observed) |
A2F | DyaPlex head-face | A2F + DyaPlex head, role S0589 P0743, 10.5–18.5 s (92 % speaking). Realized ranges in this
window: lip gap person 14.6 mm, A2F 11.5, DyaPlex 6.2, composed 11.6; neck pitch person 10.6°, A2F 13.1°, DyaPlex
24.7° (it looks down too far in this clip); chin person 7.8 mm, A2F 0.0, DyaPlex and composed 5.2; nose person
6.3 mm, A2F 0.0, composed 4.2; cheeks person 8.0 mm, A2F/composed 1.0, DyaPlex 6.3.

Caveat on the reference: the observed head comes from SMPL-H body tracking and has glitches in some roles (head
speed over 90 °/s in 100, 65 and 64 frames for P0092, P0093 and P0999; roll pinned at the ±20° clip for 45 and 283
frames in P0093 and P0999). These inflate the person's neck speed and add noise to neck r. The final video uses a
window with none. The first render (P0093, 10.8–18.8 s) crossed a glitch (roll −20° → +15° in 0.5 s) and was
replaced.

### 2026-12-06: Kian demo folder cleaned

The early renders on the 11-actuator head (`heldout_arms_on_kian`, `human_head_vs_a2f_on_kian`, and
`gr_fast_replan_on_kian`, which showed G with the copied mouth) were removed. They were never committed, and the
full-face renders replace them. `a2f_samhita_vs_kian.mp4` was re-rendered on the full face (P0743, 10.5–18.5 s):
the same A2F commands open Samhita's lips 1.3 mm and Kian's ~11.5 mm. `demos/kian/` now holds
`final_neck_up_on_kian`, `gr_on_kian_full_face` and `a2f_samhita_vs_kian`, each with a stats JSON.

### 2026-12-06: checkpoint commit

Committed and pushed to `rishabh-dyaplex` as 6f5b1ef (imports, Kian full-face head, DyaPlex head part, pilot-scale
neck-and-up results, README summary). 78 repo tests pass. The large-cohort run continues on jlian2.

### 2026-12-06: large cohort — streams, speech states, and a missing-gaze fix

- Streams for all 326 recordings built (20:35 → 21:38), pre-session voice applied, speech states cached:
  13,576 chunks, 56 GB (21:38 → 22:01).
- Head-face tokenization then failed: 16 of the 326 recordings have no eye-gaze file (no G/R teacher; 10 train,
  6 val, none in the test pairs). Rebuilding the cohort without them would have meant re-caching 56 GB, so:
  `prepare.load_part("head")` gives them neutral gaze, the tokenizer marks their head frames invalid and lists them
  (`head_without_gaze` in tokens.json), and `tower_data` never uses their frames as targets (they stay as partner
  context). The head codec sampler already skipped them. New test `MissingGaze`; 79 repo tests pass.
- `expand_head_face_cohort.sh` now skips finished steps (streams, voice, cache) and was relaunched at tokenization;
  the failed log is kept as `head-face-tokenize-large-failed-no-gaze.log`.

### 2026-12-06: large-cohort head-face tower trained

`large-head-face` (137 train conversations, 8,000 steps, 22:06 → 22:45): validation CE on 256 windows of the 23 val
conversations falls monotonically, with no turn-up:

| step | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 8,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val CE | 6.635 | 6.443 | 6.265 | 6.186 | 6.088 | 5.993 | 5.868 | 5.790 | **5.726** |
| token acc | 0.011 | 0.021 | 0.022 | 0.024 | 0.030 | 0.036 | 0.049 | 0.055 | 0.062 |

The 8-conversation pilot's best was 6.607 at step 2,000 (on its own 3 val conversations), after which it overfit.
Uniform is 6.93. More data removed the overfitting, and the curve was still falling at 8,000 steps, so a longer run
should help further. The speech-blind control (`large-head-face-blind`) started at 22:45.

### 2026-12-06: large-cohort tower on the frozen held-out suite

`heldout-large-head-face` (best checkpoint = step 8,000), conversation means over the 6 held-out roles. Cell = % of
range (person's %) and r with the person.

| arm, phase | neck | eyes | brows | lids | jaw | lips | corners | cheeks | nose | chin | neck °/s | jaw~voice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pilot, speaking | 20, 0.00 | 21, −0.01 | 30, 0.16 | 67, 0.06 | 41, 0.11 | 43, 0.04 | 45, 0.13 | 43, 0.13 | 20, −0.05 | 24, 0.02 | 14.8 (12.6) | 0.15 |
| large, speaking | 19, 0.03 | 22, −0.15 | 50, −0.27 | 68, −0.03 | 44, 0.18 | 42, 0.04 | 40, 0.03 | 25, −0.24 | 15, −0.03 | 24, 0.19 | 9.6 (12.6) | 0.09 |
| pilot, listening | 20, 0.10 | 21, −0.04 | 22, 0.07 | 60, 0.03 | 25, 0.05 | 37, 0.04 | 35, 0.01 | 47, 0.09 | 34, 0.07 | 41, 0.04 | 12.3 (9.4) | – |
| large, listening | 21, −0.11 | 24, 0.10 | 43, 0.03 | 65, 0.10 | 41, 0.11 | 51, −0.06 | 63, −0.14 | 48, −0.22 | 28, 0.02 | 39, −0.05 | 12.2 (9.4) | – |

Reading: the much lower validation CE (5.73 vs 6.61) does not show up as closer tracking of these six held-out
people. The neck is calmer (9.6 °/s, person 12.6) and the jaw follows the person slightly more (0.18 vs 0.11), but
brows and cheeks move against them (−0.27, −0.24), the jaw opens too much while listening (41 % vs 30 %), and it
follows its own voice less (0.09). This is one sampled run (top-k 200, temperature 1) on 3 conversations, so the
per-group r values are noisy. A2F's jaw (0.49 with the person, 0.46 with its voice) stays far ahead. As fixed
beforehand, the model is chosen by validation CE, so the large tower is the DyaPlex head of the final composed arm
(`heldout-a2f+large-head`, built by `run_large_suite.sh`).

### 2026-12-06: final results (large cohort included)

`scripts/gpu/run_large_suite.sh` finished at 23:20: suites for `large-head-face` and its speech-blind control, the
composed `heldout-a2f+large-head`, and the audit over all final arms (`runs/neck-up-final/final-face-audit-large.json`
and `final-face-audit-large-{speaking,listening,all}.txt`).

Speech-blind large control, validation CE: 500 6.600 → 2,000 6.251 → 4,000 5.944 → 6,000 5.668 → 8,000 **5.429**,
lower than the speech-conditioned tower's 5.726 at every point after step 3,000. Even with 137 conversations, cross-
attention to PersonaPlex states does not lower the code loss. It does buy some speech timing in the jaw (speaking jaw
r with the person 0.18 vs −0.13 blind; jaw vs own voice 0.09 vs −0.05).

Final table, speaking phase (6 held-out roles, conversation means). Cell = % of range (person's %), r.

| arm | neck | eyes | brows | lids | jaw | lips | corners | cheeks | nose | chin | neck °/s | jaw~voice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| observed person | 18 | 28 | 41 | 75 | 52 | 55 | 51 | 47 | 31 | 43 | 12.6 | 0.27 |
| A2F CPU paced | 21, 0.03 | 8, 0.02 | 5, −0.04 | 26, 0.20 | 48, 0.49 | 42, 0.24 | 45, 0.28 | 31, 0.03 | 1, 0.01 | 0 | 17.6 | 0.46 |
| DyaPlex head-face, 8 conv. | 20, 0.00 | 21, −0.01 | 30, 0.16 | 67, 0.06 | 41, 0.11 | 43, 0.04 | 45, 0.13 | 43, 0.13 | 20, −0.05 | 24, 0.02 | 14.8 | 0.15 |
| DyaPlex head-face, 137 conv. | 19, 0.03 | 22, −0.15 | 50, −0.27 | 68, −0.03 | 44, 0.18 | 42, 0.04 | 40, 0.03 | 25, −0.24 | 15, −0.03 | 24, 0.19 | 9.6 | 0.09 |
| same, speech-blind | 18, 0.16 | 23, −0.01 | 44, 0.00 | 62, −0.09 | 38, −0.13 | 44, −0.11 | 45, 0.06 | 40, 0.15 | 27, 0.13 | 29, 0.05 | 8.5 | −0.05 |
| **A2F + DyaPlex head (137)** | 19, 0.03 | 22, −0.15 | 50, −0.27 | 68, −0.03 | 48, 0.49 | 42, 0.24 | 45, 0.28 | 31, 0.03 | 15, −0.03 | 24, 0.19 | 9.6 | 0.46 |

Whole window (`all`): the 137-conversation head moves the neck at exactly the person's speed (10.1 °/s vs 10.1) and
range (22 % vs 21 %).

Videos (re-rendered, P0743 10.5–18.5 s):
- `demos/kian/final_neck_up_on_kian.mp4`: person | A2F | DyaPlex head-face (137) | A2F + DyaPlex head (137).
  Realized in this window: lip gap person 14.6 mm, A2F 11.5, DyaPlex 11.8 (8-conv. pilot: 6.2), composed 11.5; neck
  pitch person 10.6°, A2F 13.1°, DyaPlex 14.5° (pilot: 24.7°); chin person 7.8 mm, A2F 0, composed 4.1; nose person
  6.3 mm, A2F 0, composed 2.8.
- `demos/kian/dyaplex_pilot_vs_large_on_kian.mp4`: person | DyaPlex 8 conversations | 137 | 137 speech-blind.

Conclusions:
1. The arm that covers everything from the neck up best is **A2F for the mouth + DyaPlex (137 conversations) for the
   neck, eyes, brows, lids, nose and chin**: every group moves by about a person's amount, the jaw is locked to the
   voice (0.46) and the neck moves at a human speed. It is composed offline from two recordings; one live runtime
   is the next engineering step.
2. More data fixed DyaPlex's overfitting (validation CE 6.61 → 5.73) and made its motion look more natural
   (smaller head excursions, larger lip openings), but on 3 held-out conversations it is still not in step with the
   person, and speech conditioning does not yet beat its speech-blind control on validation loss.
3. Next: train longer (the curves were still falling at 8,000 steps), several sampling seeds or lower temperature
   for the held-out score, a bigger held-out set, and feeding DyaPlex's head into the A2F duplex controller live.

### 2026-12-06: wrap-up
- README updated with the 137-conversation rows, the new video and the revised next steps (status row, section 2b,
  blocked table, where results live, history).
- Laptop tests: 79/79 pass. jlian2 GPU 0 is idle; no jobs left running.
- Committed and pushed to `rishabh-dyaplex` only. No other branch was edited, merged or created.
