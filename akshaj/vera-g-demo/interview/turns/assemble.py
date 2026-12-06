"""Assemble a turn-taking conversation: anchor question i, then the robot's own PersonaPlex answer to it,
then question i+1 only after the robot has finished (no interrupting, no dead air).

Writes (in interview/):
  conv_anchor_24k.wav, conv_robot_24k.wav, conv_anchor_16k.wav, conv_robot_16k.wav
  conv_anchor_motion.npz  anchor's 21 channels on the new clock (valid only where she is really on camera)
  conv_timeline.json      per-turn offsets, captions, and the left-panel frame map
usage: assemble.py SEED_Q0 [SEED_Q1 ...]   (default seed 1 for unlisted turns)
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import scipy.signal as ss

import takes

T = Path(__file__).parent
I = T.parent
SR = 24000
VFPS = 30000 / 1001
CUT = {5: 6.55}           # closing turn: keep "Thanks for having me", drop "How can I help you today?"

qs = json.loads((T / "questions.json").read_text())
seeds = [int(s) for s in sys.argv[1:]] + [1] * (len(qs) - len(sys.argv[1:]))
segs = json.loads((I / "segments.json").read_text())
am = np.load(I / "anchor_motion.npz")
vis = am["human_valid"] > 0.5
# keep only solid on-camera stretches (>= 1 s), trimmed 0.3 s at each end so shot transitions/crossfades are never used
_d = np.diff(np.r_[0, vis.astype(int), 0]); _clean = np.zeros_like(vis)
for _a, _b in zip(np.where(_d == 1)[0], np.where(_d == -1)[0]):
    if _b - _a >= 30:
        _clean[_a + 9:_b - 9] = True
vis = _clean

anchor_parts, robot_parts, turns, frame_src, frame_hold = [], [], [], [], []
offset = 0.0
for i, q in enumerate(qs):
    a = takes.answer(T / f"a{i}_s{seeds[i]}.json", q["q_len"])
    stop = CUT.get(i, a["end"] + 0.5)            # robot audio ends here (faded)
    win = stop + 0.8                              # next question starts after a short beat
    rob, _ = sf.read(T / f"a{i}_s{seeds[i]}.wav", dtype="float32")
    anc, _ = sf.read(T / f"q{i}.wav", dtype="float32")
    n = int(win * SR)
    rob = np.pad(rob, (0, max(0, n - len(rob))))[:n].copy()
    k, f = int(stop * SR), int(0.08 * SR)
    rob[k - f:k] *= np.linspace(1, 0, f)
    rob[k:] = 0
    anchor_parts.append(np.pad(anc, (0, max(0, n - len(anc))))[:n])
    robot_parts.append(rob)

    # anchor captions shifted onto the new clock
    caps = [dict(start=offset + s["start"] - q["cut_start"], end=offset + min(s["end"], q["end"]) - q["cut_start"],
                 text=s["text"]) for s in segs
            if s["speaker"] == "anchor" and s["start"] >= q["start"] - 0.05 and s["end"] <= q["end"] + 0.05]
    # robot words (12.5 Hz text tokens) up to the cut
    words = [(offset + t, w) for t, w in takes.words(T / f"a{i}_s{seeds[i]}.json") if t < stop]
    turns.append(dict(i=i, seed=seeds[i], offset=offset, q_len=q["q_len"], window=win, robot_stop=stop,
                      cut_start=q["cut_start"], anchor_captions=caps, robot_words=words,
                      robot_text="".join(w for _, w in words)))

    # left panel frame map: real frame where the anchor is on camera, else hold her nearest real frame
    src0 = int(round(q["cut_start"] * VFPS))
    src1 = int(round((q["cut_start"] + q["q_len"]) * VFPS))
    on = np.where(vis[src0:src1])[0] + src0
    for j in range(int(round(win * VFPS))):
        s = src0 + j
        if s < src1 and vis[min(s, len(vis) - 1)]:
            frame_src.append(s); frame_hold.append(0)
        else:
            before = on[on <= s]
            frame_src.append(int(before[-1] if len(before) else on[0])); frame_hold.append(1)
    offset += win

anchor = np.concatenate(anchor_parts)
robot = np.concatenate(robot_parts)
for name, x in (("anchor", anchor), ("robot", robot)):
    sf.write(I / f"conv_{name}_24k.wav", x, SR)
    sf.write(I / f"conv_{name}_16k.wav", ss.resample_poly(x, 2, 3).astype(np.float32), 16000)

# anchor motion on the new clock (frame rate VFPS), valid only on real on-camera frames
fs, hold = np.array(frame_src), np.array(frame_hold)
human = am["human"][fs].astype(np.float32)
valid = (vis[fs] & (hold == 0)).astype(np.float32)
np.savez_compressed(I / "conv_anchor_motion.npz", time_s=np.arange(len(fs)) / VFPS, channels=am["channels"],
                    human=human, human_valid=valid, fps=np.float64(VFPS))
json.dump(dict(duration=offset, vfps=VFPS, seeds=seeds, turns=turns, frame_src=frame_src, frame_hold=frame_hold),
          open(I / "conv_timeline.json", "w"))
print(f"conversation {offset:.1f} s; robot talks {sum(t['robot_stop'] - t['q_len'] for t in turns):.1f} s; "
      f"anchor on camera {valid.mean():.0%} of frames")
for t in turns:
    print(f"  turn {t['i']} @ {t['offset']:6.1f}s  question {t['q_len']:4.1f}s  answer {t['robot_stop'] - t['q_len']:4.1f}s  "
          f"seed {t['seed']}: {t['robot_text'][-80:]}")
