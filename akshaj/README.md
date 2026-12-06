# akshaj/: conversational behaviour for Kian's head

Code, experiment scripts and results for making Kian's 11-actuator VERA head hold a conversation by itself:
generate the robot's own head and face motion from speech, fit it to what the head can physically do, and learn
from people how to show expressions the head lacks the joints for.

Everything here ran on lexi. Scripts use absolute paths under `/data/akshaj/...`; data, weights and renders stay on
lexi (see [What is not in git](#what-is-not-in-git)).

## Contents
1. [Pipeline](#pipeline)
2. [Folder map](#folder-map)
3. [Experiments and results](#experiments-and-results)
4. [How to run](#how-to-run)
5. [What is not in git](#what-is-not-in-git)
6. [Open problems and next steps](#open-problems-and-next-steps)

## Pipeline

```
interviewer audio ─► PersonaPlex (robot's reply audio + text)
                           │
both voices + partner face ─► DyaPlex-lite / DyaPlex-full ─► robot's intended motion (21 face channels, 20 Hz)
                                                                   │
                                   G: embodiment adapter (frozen, behaviour-cloned) ─► Kian actuator targets
                                                                   │
                     substitution policy (learned from human pairwise choices) ─► extra motion on the joints
                     the robot has, only where the person used a joint it lacks (nod without a neck, brow flash
                     without brows)
                                                                   │
                                   safety layer: ranges, servo speeds, gaze cap ─► MuJoCo render / hardware
```

The 21 face channels are G's input format (head yaw/pitch/roll, gaze yaw/pitch, 15 action-unit style channels,
jaw, eyes closed), from Rishabh's `speech_ai` code.

## Folder map

| folder | what it is |
|---|---|
| `dyaplex-lite/` | Small DyaPlex-style dyadic motion model trained on ~40 h of Seamless Interaction. `tokenizer.py` (causal part-aware RVQ-VAE over the 21 channels), `motion.py` (causal transformer over 10 Hz motion codes, conditioned on both speakers' HuBERT features and the partner's motion), `generate.py` (sample the robot's own motion for a conversation), `common.py` / `features.py` / `convert*.py` (data). |
| `dyaplex-full/` | The same model family retrained on all of Seamless (2,651 h train). `download_full.py`, `features_full.py`, `convert_full.py`, `prep_full.py` (pack into one memory-mapped array), `tokenizer_full.py`, `motion_full.py` (D=768, 12 layers, 106M params, resumable). `*_run1.py` are the first run's versions, kept for the record; `bad_npy.txt` lists 5 truncated feature files the loader skips. |
| `g-adapter/` | G as an embodiment adapter for any Kian actuator layout, plus the critics, human studies and RL. Details below. |
| `vera-g-demo/` | Rendering and demo tools: `play_on_kian.py` (render any motion on Kian's MuJoCo head, video or viewer), `smooth_teacher.py`, and the demo pipelines in `interview/`, `remote/` (Zoom interview), `news/` (solo news presenter), `ood/` (MediaPipe video → 21 channels; forecast evaluation), `a2f/` (audio → face baseline). |

### `g-adapter/` in detail

| file | role |
|---|---|
| `adapter.py` | G: a transformer over one token per joint (visual effect, range, speed, state, direct-mapping target) attending to 0.5 s past + 0.2 s ahead of intended motion. Output = direct mapping + learned correction, then the safety layer. Trained on randomised Kian layouts. Variants via flags (`--lam-d`, `--abs`, `--no-ahead`, `--ctx`, `--calib`, `--critic`). `adapter.py both --tag T ...` trains and evaluates. |
| `robots.py` | Robot descriptions: Kian's 11 actuators (`KIAN_ACT`), random practical Kian variants for training (`kian_robot`), the 4 held-out layouts (full, no-neck, no-brows, no-brows-no-neck), conversion to actuator units. |
| `data.py` | Seamless windows (intended motion + both speakers' speech features). |
| `observer.py` | Self-supervised "meaning" critics (`critic2`) and held-out judges (`judge2`): embed 2 s of visible face motion so it matches the conversation it happened in (InfoNCE against both speakers' HuBERT). |
| `r3.py`, `crema/extract_crema.py` | R3: an observer trained on CREMA-D face-only crowd votes (what people perceived). |
| `probes.py` | Cue detectors trained on real faces: speaking, listening, turn-start. Used to measure "cue retention". |
| `calib/calibrate_kian.py` | Render-then-track calibration of each Kian actuator's visible effect (`kian_calibration.json`). |
| `deploy_kian.py` | Run B0 (direct), B1 (direct + smoothing) or a trained G on a motion file for one layout → Kian actuator trajectory for `play_on_kian.py`. |
| `run_all.sh`, `run_kian.sh`, `run_ctx.sh`, `eval_ctx.sh` | The experiment suites below. `results_*.txt`, `SUMMARY*.txt`, `sensitivity.txt` are their outputs. |
| `substitution.py` | Stage-1 substitution layer: re-express a gesture the layout lacks (nod, head turn, brow raise) on joints it has, with one gain per link; includes the gaze cap. |
| `rl.py` | Stage-2 code: stochastic G policy, reward-model ensemble trained on pairwise choices, pessimistic reward, KL trust region to the BC policy, per-cue floor, disagreement-based pair selection. `rl.py simulate` uses a model as a stand-in rater: a code test only. |
| `study/`, `study2/`, `study3/` | Human studies 1–3 (scripts and rating pages; answer keys withheld). `study3/learn.py` fits the preference model and writes `policy_v1.json`; `analyze.py` decodes ratings; `make_compare.py` renders the side-by-side page. |
| `RL_PLAN.md` | The research plan for substitution and RL from human feedback, data-collection improvements and the stage-2 movement library. |
| `adapter_v0.py`, `demo_adapter.py`, `compose_interview.py`, `sensitivity.py` | Earlier versions and demo helpers. |

## Experiments and results

In order. Everything measured by a model (judge, critic, R3) is a simulation result, not evidence about people.
Human results are labelled as such, with the number of raters.

### 1. Rishabh's G/R on Kian (Nov 19–22)
- G was trained for Samhita's 27-joint rig; `play_on_kian.py` maps it onto Kian's 11 actuators.
- R was trained only on synthetic, rule-based votes. Imitation-only G looked more natural than G+R.
- 500 ms replanning caused ~300 ms lag; 50 ms replanning removed it. Head jitter at 50 ms came from consecutive plans
  disagreeing; temporal ensembling (decay 0.3) brought neck speed to real-person levels at a 150–250 ms lag cost.
  These options are on branch **`akshaj/fast-replan`** (`gr-replay --replan-ms --direct --ensemble`; 34 tests pass).
- G did not beat a "hold the current pose" forecast on held-out Seamless or new videos.
- On the full-capability head, imitation G mostly copied the fixed retarget with lag, so the demos below use
  DyaPlex-lite motion directly.

### 2. Conversation demos (Nov 22)
- PersonaPlex generates the robot's reply; DyaPlex-lite generates its motion; rendered on Kian.
- Interview (`interview/turns/`), remote Zoom interview with the host always on camera (`remote/`), solo news
  presenter (`news/`).
- Lip-sync audit fixed two bugs: a 120 ms lag from routing the jaw through two servo models, and a jaw clipped shut half
  the time while talking. Jaw–voice correlation: real guest 0.21, DyaPlex-lite 0.15.
- `smooth_teacher.py` fixes DyaPlex-lite's ~9° head-down drift and brow frown by 30 s neutral re-centering.

### 3. DyaPlex-lite (Nov 22)
- ~40 h of Seamless train. Best validation loss 4.05 at step 5,000 (`motion.pt`); it overfit after that.

### 4. G as an embodiment adapter on Kian layouts (Nov 23–24)
Held-out people and 4 held-out Kian layouts. Judge = cosine between a held-out judge's embedding of the robot face and
of the intended face (higher is closer); cues = how detectable speaking/listening stay (1.0 = as on the real face).

| version | what changes | judge (B0 0.340) | cues speak/listen (B0 ≈ 0.83/0.84) |
|---|---|---|---|
| K-free | weaker pull to direct mapping | **0.374** | 0.96/0.96 |
| K-abs | absolute targets | 0.370 | 0.96/0.97 |
| K-base | default | 0.368 | 0.96/0.98 |
| K-nolook | no look-ahead | 0.362 | 0.97/0.98 |
| K-ctx | + conversation context | 0.354 | 0.96/0.97 |
| K-combo | conversation critic + R3 | 0.351 | 0.95/0.94 |
| B1 | smoothing only | 0.245 | – |
| K-combo3 | strong R3 weight | 0.308 | 0.92/0.89 |
| K-imit | no observer | 0.227 | 0.16/0.32 |
| K-R3, K-R3free | R3 only | 0.226, 0.189 | 0.15/0.34, 0.04/0.25 |

With calibrated actuator effects (`--calib`) the baseline rises to 0.381 and K-ctx-cal / K-combo-cal reach 0.404 / 0.402,
but they keep less of the listening cue than direct mapping (0.88–0.92 vs ~0.99).

Takeaways:
- Conversation critics beat direct mapping on every layout, but by ~0.01–0.04, and G moves joints only 1–2% away from
  direct mapping.
- The gain **shrinks** as joints are removed (K-free: +0.042 full head, +0.026 with no brows and no neck), the opposite
  of what an adapter should do.
- Training on R3 alone games it: R3's score goes up while the speaking cue collapses.
- Root cause: the critics compare the robot's face with the human's face, so a different movement that means the same
  thing can't be rewarded. This motivated the substitution work.

### 5. Human studies
- **Study 1** (`study/`, silent single clips): superseded by study 2.
- **Study 2** (`study2/`, 240 single clips + 120 pairs, context with captions and audio, B0 vs K-combo on 4 layouts):
  the fixed test set. One rater so far.
- **Study 3, round 1** (`study3/`, 336 pairs, substitute vs plain G on the same moment and robot, random sides,
  reversed-direction controls): 24 moments from Seamless test conversations, 12 with a clear nod and 12 with a clear
  brow flash. **One rater (the designer), 44 answers.** Win rate of the substitute over G ("fits the moment better"):

  | substitute | win rate | n |
  |---|---|---|
  | nod → brows (no-neck) | 0.50 at 1×, 0.80 at 2× | 6 |
  | brow raise → eyelids open | 0.75 | 6 |
  | brow raise → eyes up | 1.00 at 2×, 0.00 at 1× | 3 |
  | nod → eyelids close | 0.00–0.25 | 6 |
  | nod → eyes dip | 0.08–0.33 | 9 |
  | reversed controls | 0.20 | 5 |

  `learn.py` (Bradley–Terry utility per link, Gaussian prior, bootstrap) switches on nod→brows, brow→lids-open and
  brow→eyes-up at 2× (`policy_v1.json`). On new moments, 2× eyes-up rolled the pupils out of view; renders of Kian's
  eyes showed most of the iris stays visible up to −0.30 rad upward gaze, so `substitution.py` caps it there.
  With one rater this is a pilot, not a result.

### 6. RL code test (simulated rater)
`rl.py simulate` with the held-out judge standing in for a person. With 233 comparisons the reward model was near chance
(56%) and RL exploited it (listening cue 0.97 → 0.01). Adding a bounded reward, reward relative to the BC policy,
ensemble pessimism, an adaptive KL trust region and a per-cue floor made it stable (cues 0.94–1.05) and, correctly,
barely moved with weak evidence (600 comparisons, 69% agreement). This checks the machinery only.

### 7. DyaPlex-full (Nov 24)
- Data: 37,739 train streams (2,651 h), 899 dev, 673 test.
- Tokenizer run 1 (peak LR 5e-4) diverged at the LR peak and saved only its last step (dev L1 0.070, worse than lite's
  0.054). Run 2 (peak 2e-4, keep best): **best dev L1 0.038**.
- Motion: run 1 crashed on 5 truncated feature files. Run 2 trained 60,000 steps (resumed once from step 8,000 after the
  session ended): **final validation loss 3.30**, still slowly improving at the end. Not directly comparable to
  DyaPlex-lite's 4.05, since the two use different tokenizers (different code vocabularies). It has not yet been
  evaluated by generating motion and rendering it.

## How to run
Environments on lexi: `/data/akshaj/vera-g-demo/a2f/.venv` (PyTorch: G, critics, DyaPlex, RL),
`/data/akshaj/vera/.venv` (MuJoCo rendering), `/data/akshaj/vera-gr/rishabh/.venv` (G/R and `gr-replay`).
Keep load low on lexi: at most 3 EGL renders and 8 data workers at once, `nice -n 10`.

```bash
PY=/data/akshaj/vera-g-demo/a2f/.venv/bin/python

# G adapter: train + evaluate one variant on Kian layouts
cd /data/akshaj/g-adapter
CUDA_VISIBLE_DEVICES=4 nice -n 10 $PY adapter.py both --tag K-free --critic critic2 --judge judge2 --robots v6 --rest --lam-d 0.05

# run a method on a motion file for one layout, then render it
$PY deploy_kian.py MOTION.npz ROBOT.wav kian-no-neck K-free out.npz
MUJOCO_GL=egl /data/akshaj/vera/.venv/bin/python /data/akshaj/vera-g-demo/play_on_kian.py out.npz --mode video --camera front_fixed --out out.mp4

# substitution study round 1: pick moments, build clips, analyse ratings, fit the policy, render the comparison
cd study3 && $PY select_moments.py && $PY build_round1.py && python3 analyze.py && python3 learn.py && $PY make_compare.py

# DyaPlex-full: tokenizer then motion (detached; resumable with RESUME_STEP / RESUME_FROM)
cd /data/akshaj/dyaplex-full && ./run_full2.sh
```

## What is not in git
- **Data and features** (Seamless Interaction, CREMA-D; ~1.2 TB): on lexi under `/data/akshaj/dyaplex-*`,
  `/data/akshaj/datasets`.
- **Weights** (`adapter_*.pt`, `r_*.pt`, `probes.pt`, DyaPlex `tokenizer.pt` / `motion.pt`) and **renders / demo
  videos**: on lexi in each folder.
- **Human-study answer keys** (`conditions.json`), selected moments with transcripts (`moments.json`) and raw ratings:
  withheld so raters stay blind and participants' speech isn't republished. The rating pages are private claude.ai
  artifacts; ask Akshaj for access.
- Demo inputs built from third-party videos (interview transcripts, speaker timelines).

## Open problems and next steps
- **More raters.** Study 3 needs 3–4 more people before stage 1 can be called; study 2 (test set) has one rater.
- **Stage 2** (`rl.py`): collect ~1.5–2k pairwise ratings with the improved protocol in `RL_PLAN.md` (meaning question,
  full-head anchors, no-gesture moments, policy-sample pairs, rater checks), then train the reward model and policy.
- **Direction under discussion:** emotion-faithful conversational expression on faces that lack parts (Kian has no lip
  corners), adapting to new faces without new human ratings via a reward on the visible face plus self-observation.
  Closest prior work: Emo-H2A (arXiv 2611.23932), ROSE (2611.20950), HAPI (2503.17046).
- **Hardware:** everything so far is simulation; a robot-learning venue will need Kian's physical head.
- **DyaPlex-full:** generate and render motion with it, and compare to DyaPlex-lite on held-out conversations.
- **G's eyelids** sit ~26% closed on average; fix before rating "eyes open" substitutes again.
