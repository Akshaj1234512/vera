# Learning substitute expressions for limited robot faces, from human preferences

Written 2026-11-24. Code: `rl.py` (this folder). Status: the loop runs end to end in simulation (simulated raters). No real-rater rounds yet.

## Current approach (updated 2026-11-24): human raters first
- **Raters are people only.** No AI model is used as a rater; the simulated-rater mode in `rl.py` is a code test.
- **G stays frozen** and reproduces the person's expression as closely as the joints allow.
- **Stage 1** (`substitution.py`, `study3/`): a small set of named substitutes re-express only what this robot can't show (nod with no neck, brow flash with no brows) on the joints it has. Each has a strength. People compare substitute vs G side by side ("fits better?", "more natural?"), with a reversed version as a control. The round-1 rating page is a private claude.ai artifact (link not published, to keep raters blind).
- **Next rounds:** a Bradley–Terry model over the substitute strengths picks the next candidates (preference bandit). Explore near the winners, and query where the model is least sure.
- **Stage 2:** once there are enough human choices, train the neural reward model and policy below (`rl.py`) on them, so substitution generalises per moment and to unrated layouts.

## The question
When a robot head lacks a joint a person would have used (no neck to nod, no brows to raise), can it learn a
**different** movement that people read the same way? And can one policy learn this for any actuator layout?

Direct mapping and imitation cannot do this: they copy the human onto whatever joints exist and lose the rest.
Our current adapter (G, K-free) beats direct mapping on model judges, but its gain **shrinks** as joints are removed
(+0.042 on the full head, +0.026 with no brows and no neck), and it moves the joints only ~2% away from direct mapping.
Two reasons: it is pulled toward direct mapping, and its critic compares the robot's face with the human's face, so a
substitution that looks different can't be rewarded.

## What is new (against the closest work we found)
| work | what it does | what it lacks for our question |
|---|---|---|
| HAPI, 2025 ([arXiv 2503.17046](https://arxiv.org/abs/2503.17046)) | pairwise human preferences → RankNet → Bayesian optimisation of android expressions (35 DOF) | static posed emotions, one robot, no conversation, no missing joints |
| Human-preference listener expressions, 2026 ([arXiv 2603.07093](https://arxiv.org/abs/2603.07093)) | listener face generation with RLHF-style critic, dyadic | virtual faces, full capability, no embodiment limits |
| ROSE, Nov 2026 ([arXiv 2611.20950](https://arxiv.org/abs/2611.20950)) | shared cross-embodiment face-motion latent → actuators | imitation: reproduces the human, can't invent substitutes |
| Morphology-independent imitation, 2026 ([arXiv 2603.07068](https://arxiv.org/abs/2603.07068)) | expression → actuators for different faces | imitation, static |
| Conversational animatronic mechanisms, RSS 2026 ([arXiv 2607.11688](https://arxiv.org/abs/2607.11688)) | designs face mechanisms, speaking/listening motion from audio | changes the hardware rather than the behaviour; imitation |
| Emo, Science Robotics 2024 ([Columbia](https://www.engineering.columbia.edu/about/news/robot-smiled-back)) | self-model + anticipatory co-expression | full 26-actuator face, imitation |
| BRIDGE, 2025 ([arXiv 2509.26605](https://arxiv.org/abs/2509.26605)) | BC then online preference fine-tuning | generic control; no faces or embodiment |

Our contribution, as far as our search found (not exhaustive):
1. **Function, not resemblance.** The reward is people's judgement of what the robot's reaction *communicates at that
   moment in the conversation* (with the audio and captions), not how close it is to the human face. So a robot
   can be rewarded for a movement no human would make.
2. **One capability-conditioned policy for every layout.** The policy and the reward model both take the robot's
   joints as a set of tokens (visual effect, range, speed). Preferences collected on one layout inform the others,
   and a joint can be removed without retraining.
3. **A measurable substitution claim.** We can test whether, when a joint is removed, its communicative role
   (e.g. acknowledging while listening) moves onto other joints, and whether people prefer that.

## Method (rl.py)
**Policy π.** Starts as the behaviour-cloned adapter (K-free). Output = direct mapping + learned offset + exploration.
Exploration noise is smooth over ~0.3 s, so a sample looks like a gesture (a nod, a blink, a brow flash), not jitter.
The safety layer (range and speed limits) is unchanged.

**Reward model R.** An ensemble of 5 networks trained on pairwise choices (Bradley–Terry). Input = what the rater
saw and heard: the robot's actuator trajectory, the robot's joints, and both speakers' speech. It never sees the
human face the motion came from. Output is bounded, so no motion can get an unbounded score.

**Policy update.** Maximise the reward *relative to the BC policy on the same moment*, minus the ensemble's
disagreement (pessimism: if the reward models disagree, the policy gets no credit). Two guards:
- a trust region: KL(π ‖ π_BC) is held near a target by an adaptive weight, so the policy only moves as far as the
  evidence allows;
- a per-cue floor: the speaking, listening and turn-start cues, measured by detectors trained on real faces, may
  not get worse than under BC. (This is the guard that the R3-only runs lacked.)
Gradients are pathwise through the rollout and the reward model.

**Query selection.** For each moment and layout, sample ~6 candidates (mean, and 0.5×, 1×, 2× exploration) plus
direct mapping. Ask people about the pairs where the reward models disagree most (BALD / mutual information).

**Rounds.** fit R → update π → render new candidates → collect choices → repeat. ~1,000–2,000 choices per round.

## Rating
New page: two clips of the same moment, side by side, with the conversation audio and captions;
"Which reaction fits better here?" plus an optional "neither / both bad". ~5 s per choice.
The existing page (study2) is kept unchanged as a **fixed test set**: it is never used for training.

## Hypotheses and tests
- **H1.** After 2–3 rounds, people prefer π over BC and over direct mapping on the held-out layouts
  (test-set preference rate > 50%, by rater-clustered bootstrap).
- **H2.** π's gain over direct mapping does **not** shrink as joints are removed (the opposite of the current adapter).
- **H3 (substitution).** On no-neck layouts, π's lid/brow/eye activity rises around listening acknowledgements more
  than direct mapping's does, and the clips where it does are the ones people prefer.
- **Controls.** BC + the same number of human labels used for plain supervised fine-tuning (no RL); RL with the
  model judge as reward instead of people (shows whether human data matters).

## Risks
- With few choices, R is weak and the policy (correctly) barely moves. The simulation says ~1,500 choices/round is the
  minimum to see movement; more is better.
- Raters judge the simulated face; the substitutes must be re-checked on the physical head.
- People may simply prefer near-human motion. That is a result too (it bounds what substitution can buy).

## Decisions 2026-11-24 (after round 1 with one rater)
- **Stage 1 closes after 3–4 more raters** on the round-1 page. Then: final analysis (per-substitute win rate with
  rater-clustered intervals, beats-reversed check, repeat consistency, with/without the designer's ratings) and a
  final policy v1. Stage 1 is then a pilot result, not the main data source.
- **Stage 2 starts next**, and its data collection is the main effort (target 1,500–2,000 ratings before training the
  reward model, then rounds of RL + rating).
- **Gaze limit:** upward eye pitch is capped at −0.30 rad (renders in `eyecal/`: most of the iris stays visible up to
  there; at the −0.45 joint limit only the whites show). Up-glances are allowed; eye-rolls aren't. Applied in
  `substitution.apply`; stage 2 applies the same cap in its safety layer.

## Stage-2 data collection: what to change
1. **Meaning test, not only preference.** Single clips with study2's labels ("what is the robot doing?"). Substitution
   works if the substituted clip's labels move toward the full head's labels for the same moment.
2. **Full-head anchors.** Pairs of limited head + policy vs full head, so we can report how much of the gap is closed.
3. **No-gesture moments** (about 20%), so the policy learns when to do nothing extra.
4. **Policy-sample pairs.** Most pairs compare two samples of the current policy, chosen where the reward-model
   ensemble disagrees most, not only hand-designed substitutes vs G. This is what gives the reward model coverage.
5. **Replace "which looks more natural?"** It matched "which fits better?" on 36 of 40 answers in round 1. Use the
   meaning question instead, plus an optional "both look wrong" button (a clip that is bad for both is information).
6. **Rater quality.** Keep 4 repeats per rater; add 2 obvious-bad pairs (reversed or frozen face) as attention checks;
   log whether the clip played to the end and the time to answer, to filter careless answers.
7. **Balanced coverage.** Assign pairs in blocks by rater index so every pair gets ≥2 ratings before any gets a 4th
   (round 1 assigns at random, so coverage is uneven).
8. **Raters who don't know the project.** Lab members expect substitutes to help; report results with and without them.
9. **DyaPlex-generated motion** in a later round (once DyaPlex-full is trained), since the deployed robot runs on it.
10. **Fix G's droopy eyelids first** (G's lids sit about 26% closed on average), so "eyes open" substitutes aren't
    winning by repairing G.

## Stage-2 exploration: which movements to sample
Random per-joint noise almost never produces a meaningful gesture, so exploration samples from a library of
**gesture primitives** that Kian can perform, with randomised parameters, on top of G. People's ratings then decide
which ones, when, and how strongly.

| joint group | primitives | typical meaning |
|---|---|---|
| gaze | up-glance (≤ −0.30 rad), side glance / look away, look back at partner, quick saccade, slow drift | thinking; holding the turn; giving the turn; attention |
| eyelids | blink, slow blink, double blink, squint, widen, half-lid | acknowledging; amusement/doubt; surprise/interest; relaxed |
| brows (if present) | flash, raise-and-hold, lower/frown, one-sided raise | emphasis/greeting; question; concentration/doubt; skepticism |
| neck (if present) | single nod, double nod, slow nod, shake, chin lift, turn toward/away | acknowledging; agreeing; disagreeing; engagement |
| jaw | slight drop, press closed | about to speak / surprise; holding back |
| combinations | brow raise + widen; up-glance + squint; nod + blink; look away + look back | surprise; thinking; acknowledging; turn hand-over |

**Parameters sampled per primitive:** amplitude (0.25–1.5× typical), duration (150–800 ms), onset relative to a
conversational cue (partner pause, end of a question, own turn start, stressed word; −300 to +300 ms), repetitions (1–3).

**Background motion (noise that should be there):** natural blink rate (about 15–20 per minute, jittered), small
micro-saccades, and slow low-amplitude gaze drift, so the robot is never frozen between gestures. Smooth
gesture-scale noise (about 0.3 s) on amplitudes and timing.

**Hard limits on every sample:** joint ranges and servo speeds, the gaze cap above, blink rate within human range
(no rapid flutter), no gesture longer than its cue window.
