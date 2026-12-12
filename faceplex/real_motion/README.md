# Phase 2 real conversational motion

This pilot uses `SeamlessInteractionTalk` from the pinned [UniLS-Talk release](https://huggingface.co/datasets/xg-chu/UniLSTalkDataset/tree/87ca0ed6899bc601d05ccdea4a956708cf5ac2c1). This subset pairs the two speakers from Seamless Interaction. The `TalkMotionOnly` subset has motion and no audio. The paired LMDB is 129.7 GB. The fetch tool reads only the index pages and values needed for the selected keys with HTTP range requests. The full pair index is 11.8 MB and is needed only when selecting samples.

## Pilot and partitioning

`pilot.json` freezes six distinct 16-second conversations, with three train, one validation, and two test pairs. The selection preserves upstream split labels. The published index has some participant-ID overlap across splits, so training selection reserves all published validation and test participant IDs and conversation IDs. The manifest also checks for overlap across its selected splits. Participant suffix variants such as `P0120A` and `P0120` are grouped conservatively. Seamless Interaction documents occasional misassigned IDs, so the guarantees apply to the released metadata. Keep the two test pairs fixed for comparisons.

Five pilot pairs have labeled speech. One training window has audio and motion with both speech masks clear. Preserve the masks as supplied and treat listening as `partner speaking & self not speaking`. Keep both mask values during overlap and keep both clear during silence.

## Motion and timeline

Each raw per-speaker record contains a 112-column `motioncode` array, a mono 16 kHz `audio` array, a 25 Hz binary `speech_mask`, and a separate static shape code. The converter follows the [UniLS loader’s channel selection](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/data/sitalk_data.py) and keeps values in the released [FLAME rotation-vector convention](https://github.com/xg-chu/UniLS/blob/9cad5969d6c05570d09222cdd0e7951d958243b1/core/libs/flame_model/FLAME.py).

| Field | Zero-based raw columns | Output columns | Representation |
|---|---|---|---|
| Expression | 0–99 | 0–99 | 100 FLAME coefficients |
| Head | 100–102 | 100–102 | FLAME root rotation vector XYZ, radians |
| Jaw | 103 | 103 | Jaw rotation-vector X component, radians |
| Eyes | 106–107, 109–110 | 104–107 | Left XY then right XY, joint-local rotation-vector components, radians |

The selected channels match [FacePlex v2](https://arxiv.org/pdf/2606.30145v2) in group sizes and frame rate. The paper does not provide enough detail to verify the real-data fitting, axis conventions, normalization, or exact column mapping independently. The prepared data retains the verified UniLS convention. Head motion stays in its recorded frame with no per-clip centering. The raw records retain jaw Y/Z, eye Z, and the static shape code. The 108-column arrays use measured source values for every retained channel.

The two records in a pair share the same source window. Output arrays use the same speaker order, with motion `[2, F, 108]`, audio `[2, F × 640]`, and speaking masks `[2, F]`. Frame `f` starts at clip time `f/25`, and its audio starts at sample `640*f` in each mono track. The NPZ includes the source start in seconds, both record keys, original lengths, channel names, and split. Preparation rejects mismatched lengths and unexpected explicit rates. All six pilot pairs use all 400 source frames and all 256,000 audio samples per speaker. See the [verification report](VERIFICATION.md) for the reproducibility checks and the limits of source audio-to-face alignment.

## Run from the server’s repo root

```bash
py=faceplex/.venv/bin/python
root=data/faceplex/phase2

"$py" -m faceplex.real_motion.prepare fetch
"$py" -m faceplex.real_motion.prepare prepare
"$py" -m faceplex.real_motion.prepare inspect

"$py" -m faceplex.real_motion.plots \
  "$root/prepared/val/V00_S1304_I00001187_P####_start_0032.npz" \
  "$root/prepared/test/V00_S1320_I00000211_P####_start_0080.npz"
```

To prepare one more training pair while keeping the pilot’s evaluation set fixed:

```bash
"$py" -m faceplex.real_motion.prepare select "$root/expanded.json" \
  --extend faceplex/real_motion/pilot.json --train 4 --val 1 --test 2
"$py" -m faceplex.real_motion.prepare fetch --manifest "$root/expanded.json"
"$py" -m faceplex.real_motion.prepare prepare --manifest "$root/expanded.json"
```

The fetch command defaults to a 64 MiB LMDB range budget and caches individual records. Raw and prepared data and the plots stay under `data/faceplex/phase2/` on the server’s data disk. From the Mac, copy the plots with `scp 'jiachen:~/vera/data/faceplex/phase2/plots/*.png' .`.
