# Richard (Jiacheng Liang): speech AI models

My work on the VERA speech-model side. Everything lives in this folder; nothing outside it is changed.

| Folder | What | Status |
| --- | --- | --- |
| [`event-g/`](event-g/) | Event-based Model G prototype: a causal Transformer with one capability token per cue head and role/timing outputs. It's a design alternative to Rishabh's trajectory G (`rishabh-gr-model` branch). | Synthetic data only; passes 5 smoke checks (shape, disabled head never fires, causality, overfits one batch, 3.4M params) |
| [`personaplex/`](personaplex/) | PersonaPlex 7B speech states for the Seamless streams, and an experiment adding them to Rishabh's G | States captured for all 54 streams (182 min); the G result is inconclusive under synthetic votes. See [`results.md`](personaplex/results.md) |
| [`cue/`](cue/) | Speech cue predictor: does audio, the listener's own motion, or PersonaPlex predict a real listener's next-500 ms acknowledgment? | Audio + motion reaches 0.68 AUROC on unseen people; PersonaPlex states add nothing on top, at any of layers 4–32, with linear or neural-network probes. See [`cue/README.md`](cue/README.md) |

## Data on Jiachen's 244 server (`~/vera/lexi/`, i.e. `/media/Data/vera/richardliang/lexi/`)

Lexi is no longer used for VERA work. Everything below was copied from Lexi on 2026-12-07, and all 4,422 files were checksum-verified against the originals.

| Path | Contents |
| --- | --- |
| `vera-team/personaplex-states/{dev,test}/<agent>/states.npz` | PersonaPlex states: 4096-dim at 12.5 Hz, one file per Seamless stream (54), ready for `gr-prepare --embeddings` |
| `vera-team/cue/pp-layers/{dev,test}/<agent>/layers.npz` | PersonaPlex layers 4, 8, …, 28 plus the final state, per frame, for the same 54 streams |
| `vera-team/cue/data/` | The cue chunks (`dev.npz`, `test.npz`) and their per-layer features (`*-layers.npz`) |
| `vera-team/cue/runs/` | Raw outputs of the cue probes (the committed copies are in `cue/results/`) |
| `vera-team/gr-personaplex/` | Streams with PersonaPlex context, plus checkpoints and held-out scores for the PersonaPlex G/R runs |
| `datasets/README.md` | Dataset sheet: what each set gives G and R, size, license, access |

Not copied: the Learning2Listen (53 GB) and BEAT2 (16 GB) downloads, which are public and can be fetched again, and the Python environments.

## Running on the 244 server

Keep environments, caches and outputs under `~/vera` (the data disk), because the system disk is nearly full. The system Python is 3.10 with no pip, so the code runs in a Python 3.12 environment at `~/vera/envs/py312`. Coordinate GPU use with the team.

```sh
export TMPDIR=~/vera/tmp HF_HOME=~/vera/.cache/huggingface
export RISHABH_CODE=~/vera/code/rishabh-gr   # checkout of the rishabh-gr-model branch
~/vera/envs/py312/bin/python ...
```
