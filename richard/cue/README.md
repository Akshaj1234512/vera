# Speech cue predictor

At a 500 ms boundary in a real conversation, can we predict whether the listener is about to acknowledge (nod) in the next 500 ms? And does PersonaPlex's speech state help beyond plain audio features and the listener's own recent motion?

## Data

Seamless Interaction streams from `gr-prepare --embeddings`, on the same 500 ms grid and validity checks as `rishabh/speech_ai/gr_dataset.py`, keeping every chunk:

| Split | Chunks | Use |
| --- | --- | --- |
| dev (46 streams, 13 people groups) | 15,543 | Training and every choice (5-fold person-disjoint CV) |
| test (8 streams, 4 groups) | 3,009 | Scored once at the end; 15.6% are acknowledgments |

The label is Rishabh's `human_intent` rule applied to the listener's **measured** next 500 ms: no signal, neutral acknowledgment, or enthusiastic. It's a rule on real motion, not a human rating.

## Inputs (all known at the boundary)

- **audio**: last 500 ms of the 8 audio features (both speakers' level, pitch, voicing, activity)
- **motion**: the listener's own last 500 ms of motion (21 channels + validity)
- **pp**: PersonaPlex 7B last-layer state, averaged over the last 7 frames and PCA-reduced on the training fold

## Results (held-out people, any-acknowledgment AUROC, chance 0.5)

First pass, PCA-64 and C = 0.1 ([`results/probe-k64.json`](results/probe-k64.json)):

| Inputs | Test AUROC |
| --- | --- |
| audio | 0.618 |
| motion | 0.650 |
| pp | 0.582 |
| audio + motion | **0.670** |
| audio + motion + pp | 0.642 (gain CI −0.040 to −0.015) |

Regularization sweep, chosen on dev CV only ([`results/sweep.json`](results/sweep.json)):

| PersonaPlex dims | Dev CV AUROC (best C) |
| --- | --- |
| none (audio + motion) | 0.696 |
| 4 | 0.695 |
| 16 | 0.691 |
| 64 | 0.684 |
| 256 | 0.665 |

The best settings on test were audio + motion at 0.683 and audio + motion + pp(4) at 0.680 (gain CI −0.005 to −0.001).

## Takeaways

1. **Acknowledgments are predictable above chance from what's available live.** Audio plus the listener's own motion gives about 0.68 AUROC on unseen people.
2. **Last-layer PersonaPlex states don't add anything on top.** The first-pass drop was mostly overfitting. With strong regularization it shrinks to about 0.003, but it never turns into a gain, and every added dimension makes it worse. Alone, PersonaPlex is above chance (0.58), so it does carry some cue information, but nothing that audio and motion don't already have.
3. **Caveats:**
   - The best C (0.001) sits at the edge of the grid.
   - The probes are linear.
   - Only the last layer is used. Rishabh's DyaPlex setup uses all 32 layers, and a middle layer may carry more prosody.
   - The labels come from a rule, not from people.

## Run

```sh
export RISHABH_CODE=/path/to/vera-gr-model/rishabh
python richard/cue/build_chunks.py STREAMS/dev/streams.json data/dev.npz
python richard/cue/build_chunks.py STREAMS/test/streams.json data/test.npz
cd richard/cue
python probe.py ../../data/dev.npz ../../data/test.npz --out results/probe-k64.json
python sweep.py ../../data/dev.npz ../../data/test.npz --out results/sweep.json
```

Both scripts are CPU only (scikit-learn); the sweep takes about 5 minutes with 16 threads.
