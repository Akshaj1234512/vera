# Speech cue predictor

At a 500 ms boundary in a real conversation, can we predict whether the listener is about to acknowledge (nod) in the next 500 ms? And does PersonaPlex's speech state help beyond plain audio features and the listener's own recent motion?

## Data

Seamless Interaction streams from `gr-prepare --embeddings`, on the same 500 ms grid and validity checks as Rishabh's `speech_ai/gr_dataset.py` (branch `rishabh-gr-model`), keeping every chunk:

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
2. **PersonaPlex states don't add anything on top, at any layer** (see Middle layers below). The first-pass drop was mostly overfitting. With strong regularization it shrinks to about 0.003, but it never turns into a gain, and every added dimension makes it worse. Alone, PersonaPlex is above chance (0.58), so it does carry some cue information, but nothing that audio and motion don't already have.
3. **Caveats:**
   - The best C (0.001) sits at the edge of the grid.
   - The probes are linear.
   - The labels come from a rule, not from people.

## Middle layers ([`results/layers.json`](results/layers.json))

PersonaPlex was re-run on all 54 streams, capturing the outputs of transformer layers 4, 8, …, 28 (of 32) per frame ([`../personaplex/pp_layers_extract.py`](../personaplex/pp_layers_extract.py)). Two checks passed:

- The re-run's final state matches the original `states.npz` exactly.
- The CUDA-graph capture matches an eager run on every layer.

The layers were aligned to the same chunks ([`build_layer_chunks.py`](build_layer_chunks.py)), and the final-state column reproduces `pp_mean` exactly. Each layer was then probed like the sweep, with PCA size and C chosen on dev CV ([`probe_layers.py`](probe_layers.py)).

| Layer | PersonaPlex alone: dev CV | alone: test | audio + motion + layer: test | gain over audio + motion (95% CI) |
| --- | --- | --- | --- | --- |
| 4 | 0.580 | 0.567 | 0.683 | −0.001 to 0.001 |
| 8 | 0.579 | 0.572 | 0.683 | −0.001 to 0.002 |
| 12 | 0.586 | **0.598** | 0.676 | −0.013 to 0.001 |
| 16 | **0.594** | 0.581 | 0.673 | −0.017 to −0.001 |
| 20 | 0.586 | 0.559 | 0.673 | −0.016 to −0.002 |
| 24 | 0.589 | 0.569 | 0.675 | −0.014 to −0.001 |
| 28 | 0.589 | 0.582 | 0.675 | −0.015 to 0.000 |
| final | 0.593 | 0.595 | 0.680 | −0.005 to −0.001 |

Audio + motion alone scores 0.696 on dev CV and 0.683 on test. Its best C is 0.001, now inside the grid, so the earlier edge caveat is resolved.

- **The layer choice doesn't change the answer.** Every layer is a little above chance on its own (0.56–0.60), and the middle and late layers are slightly better than the early ones.
- **Adding any layer to audio + motion leaves dev CV at 0.695–0.696.** On test, nothing is gained: layers 4 and 8 are neutral, and layers 16–28 are slightly worse.
- **The cue information in PersonaPlex is already covered by the 8 audio features and the listener's own motion,** at least for a linear probe over a 500 ms window.
- **Untested:**
  - longer context windows
  - layers 1–3 and 29–31
  - combining layers

## Nonlinear check ([`results/mlp.json`](results/mlp.json))

Is the linear probe just too simple to use PersonaPlex? [`mlp_probe.py`](mlp_probe.py) repeats the layer test with a small neural network:

- **Model:** 2 hidden layers with ReLU and dropout 0.3, class-balanced loss.
- **Early stopping:** on a held-out slice of the training people.
- **Tuning:** hidden size (64 or 256) and weight decay (1e-4 or 1e-2), chosen on dev CV.
- **Scoring:** test is an average over 3 seeds.
- **PersonaPlex input:** PCA-256, fit on the training fold only.

| Inputs | Dev CV | Test | Gain over audio + motion (95% CI) |
| --- | --- | --- | --- |
| audio + motion | 0.689 | **0.702** | |
| + layer 4 | 0.680 | 0.680 | −0.036 to −0.007 |
| + layer 8 | 0.684 | 0.678 | −0.038 to −0.009 |
| + layer 12 | 0.683 | 0.680 | −0.035 to −0.008 |
| + layer 16 | 0.690 | 0.686 | −0.031 to −0.002 |
| + layer 20 | 0.684 | 0.675 | −0.040 to −0.015 |
| + layer 24 | 0.681 | 0.678 | −0.037 to −0.010 |
| + layer 28 | 0.684 | 0.679 | −0.039 to −0.009 |
| + final | 0.679 | 0.675 | −0.042 to −0.014 |

- **The neural network doesn't find anything the linear probe missed.** On test, every PersonaPlex layer makes it worse, with every CI below zero. On dev CV, the best layer (16) only ties the baseline.
- **The extra flexibility mainly lets it overfit** the 4096-dim speech states to the 13 training groups of people.
- **The network isn't more accurate than the linear probe overall.** Its audio + motion test score (0.702) is higher than the linear one (0.683), but on dev CV it is lower (0.689 vs 0.696), so the gap is likely noise across the 4 test groups.
- **Conclusion:** for predicting a listener's next-500 ms nod, PersonaPlex states add nothing over 8 audio features and the listener's own motion, with linear or nonlinear probes and at any layer.

## Run

```sh
export RISHABH_CODE=/path/to/rishabh-gr-model   # checkout root; contains speech_ai/
python richard/cue/build_chunks.py STREAMS/dev/streams.json data/dev.npz
python richard/cue/build_chunks.py STREAMS/test/streams.json data/test.npz
cd richard/cue
python probe.py ../../data/dev.npz ../../data/test.npz --out results/probe-k64.json
python sweep.py ../../data/dev.npz ../../data/test.npz --out results/sweep.json

# middle layers (GPU, about 3 min per stream)
python richard/personaplex/pp_layers_extract.py PERSONAPLEX_STATES pp-layers --gpus 6,7 --layers 4,8,12,16,20,24,28
python richard/cue/build_layer_chunks.py data/dev.npz STREAMS/dev/streams.json pp-layers/dev data/dev-layers.npz
python richard/cue/build_layer_chunks.py data/test.npz STREAMS/test/streams.json pp-layers/test data/test-layers.npz
cd richard/cue && OMP_NUM_THREADS=4 python probe_layers.py ../../data/dev.npz ../../data/dev-layers.npz \
    ../../data/test.npz ../../data/test-layers.npz --out results/layers.json --workers 9

# nonlinear check (GPU, about 10 min)
cd richard/cue && python mlp_probe.py ../../data/dev.npz ../../data/dev-layers.npz \
    ../../data/test.npz ../../data/test-layers.npz --out results/mlp.json
```

Both scripts are CPU only (scikit-learn); the sweep takes about 5 minutes with 16 threads.
