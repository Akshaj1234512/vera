# DyaPlex reproduction (`dyaplex/`)

A reproduction of **DyaPlex: Full-Duplex Speech-Motion Model for Dyadic Interaction** ([arXiv 2606.03874v1](https://arxiv.org/abs/2606.03874)), driving Samhita's expressive face rig (`../rig/`) through the existing `speech_ai` replay path.
NVIDIA has not released DyaPlex code or weights. Everything here is built from the paper plus pinned upstream code.

| Module | Paper | What it is |
|---|---|---|
| `config.py` | all | `REFERENCE` (paper scale) and `TINY` (smoke test) configs; every value tagged paper / inherited / assumption |
| `data.py` | §5, App. C, D.3 | Seamless pairs → validity masks, 180° x flip, Savitzky–Golay, 30 → 25 fps, SMPL-X order, 6D, part features, normalization, VAD |
| `codec.py` | §3.2, D.3 | Four causal part RVQ-VAEs built from GestureLSM's own `Encoder`/`Decoder`/`ResidualVQ` (`causal=True`, `down_t=1`), token bands |
| `speech.py` | §3.1, §4.1, D.1 | PersonaPlex `LMModel`/`LMGen` with hooks on all 32 blocks; hybrid prompt layout; teacher-forced and streaming states |
| `layout.py` | §4.2–4.3, Eq. 1–2 | 46-token dyadic interleaving, q_pos, supervised targets, band masks, VA labels |
| `tower.py` | §4.2–4.3, Eq. 3–4 | Motion tower (self-attention → time-aligned cross-attention → SwiGLU), band-masked CE + β·VA loss, Table 2 ablation switches |
| `generate.py` | §4.4, Eq. 5, D.2 | Training loop (AdamW 3e-4, betas 0.9/0.95, wd 0.1, clip 1.0) and the streaming sampler (agent-only / both-speaker, KV cache) |
| `rig.py` | — | Decoded agent motion → 21 human channels → `gr-prepare` → `gr-replay --policy projected` on the 27-actuator rig |
| `e2e.py` | review §7 | The smallest end-to-end test and its pass criteria |
| `metrics.py` | §5, E.1 | FGD, Diversity, BeatAlign, P-FD, Δ-User (ViBES Fréchet and BeatAlign, A2P diversity) |
| `fk.py` | §5, D.3 | Neutral SMPL-X joint forward kinematics, zero translation (needs `SMPLX_NEUTRAL.npz`) |
| `extract.py` | §4.1, D.1 | `extract-states`: per-layer PersonaPlex states for both role orders (`--real` on a CUDA host, `--tiny` locally) |
| `sources.py` | — | Reads the official Seamless download layout and the local per-feature layout |
| `prepare.py` | §5, C, D.3 | Filters, 25 fps part features (float16), normalization, manifest, splits, test330 |
| `codec_train.py` | §3.2, D.3 | `train-codec` (GestureLSM recipe, resumable) and `tokenize` |
| `streams.py` | §4.1, D.1 | `build-streams`: Mimi codes, inner monologue, voice prompt per participant |
| `tower_data.py`, `train_tower.py` | §4.1–4.3, D.2 | Online PersonaPlex states, DDP training (torchrun), variants, ablations |
| `evaluate.py` | §5, E.1 | Table 2 protocol; also scores baseline predictions |
| `infer.py` | §4.4 | Trained checkpoint → agent motion → Samhita's rig video |
| `face_extract.py` | C.2 | SPECTRE wrapper (runs in SPECTRE's own environment; untested here) |
| `baselines.py` | E.2–E.3 | DualTalk / A2P data export (see BASELINES.md) |
| `bench.py` | §5 runtime | Reference-size motion tower latency at 4096 / 1024 motion tokens with an 89-frame speech window |

**VERA neck-and-up layouts (compact, face rig only).** `face-v1` = the face codec (jaw 6D + 24 Seamless FAUs).
`head-face-v1` = a derived `head` part first, then the face codes (6 codes per 25 fps frame). The `head` part is the
neck (joint 12) and head (joint 15) 6D rotations, taken from the `upper` features (columns 18:24 and 36:42), plus
eye gaze yaw/pitch (`parts/gaze/<id>.npy`, written by `scripts/vera_add_gaze_part.py` from the G/R teacher). It has
no arm, hand, torso or leg joints. It is a 2-stage RVQ that reuses the upper code band, so the vocabulary and the
reference layout are unchanged. Train with `train-codec --part head`, tokenize with
`tokenize --face-only --layout head-face-v1`, and train with `train-tower --motion-layout head-face-v1`.
`infer` decodes the neck to head yaw/pitch/roll and the gaze to the eyes (`rig.head_channels`).

Assumptions, stand-ins and paper inconsistencies are listed in [DEVIATIONS.md](DEVIATIONS.md).
**Training on CUDA: follow [GPU_RUNBOOK.md](GPU_RUNBOOK.md).** Baselines: [BASELINES.md](BASELINES.md).
Toy-scale check of every stage on CPU: `bash scripts/dyaplex_smoke_pipeline.sh`.

## Commands (run from the repo root)

```sh
.venv/bin/pip install einops tqdm sphn sentencepiece safetensors librosa   # PersonaPlex imports, BeatAlign onsets
.venv/bin/python -m dyaplex fetch-upstream                            # PersonaPlex @3428dfd, GestureLSM @f52ac2f -> third_party/
.venv/bin/python -m unittest tests.test_dyaplex -v                   # fast checks
.venv/bin/python -m dyaplex e2e --out runs/dyaplex-e2e               # smallest end-to-end test (~CPU/MPS)
.venv/bin/python -m dyaplex e2e --out runs/dyaplex-e2e --resume --tower-iterations 800   # reuse codecs, continue the tower
.venv/bin/python -m dyaplex extract-states --tiny --pairs 2 --out runs/dyaplex-extract-tiny
.venv/bin/python -m dyaplex extract-states --real --pairs 2 --out runs/pp-states   # CUDA host, after accepting the PersonaPlex license
.venv/bin/python -m dyaplex bench --out runs/dyaplex-bench/bench.json
.venv/bin/python -m dyaplex config                                    # reference vs tiny configuration
```

The e2e test needs the Seamless pairs already under `data/seamless-motion/naturalistic-dev`, which `gr-seamless` downloads. It fetches the missing SMPL-H arrays itself (about 2 MB per participant).
