"""Turn-taking conversation for the Zoom interview: host question i (real audio+video of the host),
then the robot's own PersonaPlex answer while the host's tile shows her real LISTENING footage
(taken from when she listened to the real guest; the guest's audio and video are never used).
Writes ../conv_{host,robot}_{24k,16k}.wav, ../conv_host_motion.npz, ../conv_timeline.json
usage: assemble.py [seed_q0 seed_q1 ...]"""
import json, sys
import numpy as np, soundfile as sf, scipy.signal as ss
import takes
R = ".."; SR = 24000
qs = json.load(open("questions.json"))
# take spec per turn: "a1" = plain run seed 1, "b2" = run with a 4 s silent lead-in (trimmed), seed 2
seeds = sys.argv[1:] + ["a1"] * (len(qs) - len(sys.argv[1:]))
words = json.load(open(f"{R}/words.json"))
hm = np.load(f"{R}/interviewer_motion.npz"); vfps = float(hm["fps"]); NF = len(hm["time_s"])
host, robot, turns, fsrc = [], [], [], []
off = 0.0
for i, q in enumerate(qs):
    tag, sd = seeds[i][0], seeds[i][1:]; pre = 4.0 if tag == "b" else 0.0
    name = f"{tag}{i}_s{sd}"
    a = takes.answer(f"{name}.json", q["q_len"] + pre)
    stop = a["end"] - pre + 0.5; win = stop + 0.8
    rob, _ = sf.read(f"{name}.wav", dtype="float32"); rob = rob[int(pre * SR):]
    hst, _ = sf.read(f"q{i}.wav", dtype="float32")
    n = int(win * SR)
    rob = np.pad(rob, (0, max(0, n - len(rob))))[:n].copy(); k, f = int(stop * SR), int(0.08 * SR)
    rob[k - f:k] *= np.linspace(1, 0, f); rob[k:] = 0
    host.append(np.pad(hst, (0, max(0, n - len(hst))))[:n]); robot.append(rob)
    caps = [dict(start=off + w["start"] - q["cut_start"], end=off + w["end"] - q["cut_start"], word=w["word"])
            for w in words if q["start"] - 0.1 <= w["start"] <= q["end"]]
    rw = [(off + t - pre, w) for t, w in takes.words(f"{name}.json") if pre <= t < stop + pre]
    turns.append(dict(i=i, seed=seeds[i], offset=off, q_len=q["q_len"], window=win, robot_stop=stop,
                      host_words=caps, robot_words=rw, robot_text="".join(w for _, w in rw), question=q["text"]))
    L0, L1 = int(q["listen_start"] * vfps), int(q["listen_end"] * vfps)
    for j in range(int(round(win * vfps))):
        t = j / vfps
        if t < q["q_len"]:
            fsrc.append(int(q["cut_start"] * vfps) + j)                 # her real video while she asks
        else:
            m = int((t - q["q_len"]) * vfps)
            fsrc.append(L0 + m % (L1 - L0))                             # her real listening footage
    off += win
fsrc = np.minimum(np.array(fsrc), NF - 1)
for name, x in (("host", np.concatenate(host)), ("robot", np.concatenate(robot))):
    sf.write(f"{R}/conv_{name}_24k.wav", x, SR)
    sf.write(f"{R}/conv_{name}_16k.wav", ss.resample_poly(x, 2, 3).astype(np.float32), 16000)
np.savez_compressed(f"{R}/conv_host_motion.npz", time_s=np.arange(len(fsrc)) / vfps, channels=hm["channels"],
                    human=hm["human"][fsrc], human_valid=hm["human_valid"][fsrc], fps=np.float64(vfps))
json.dump(dict(duration=off, vfps=vfps, seeds=seeds, turns=turns, frame_src=fsrc.tolist()), open(f"{R}/conv_timeline.json", "w"))
print(f"conversation {off:.1f} s, robot talks {sum(t['robot_stop'] - t['q_len'] for t in turns):.1f} s")
for t in turns:
    print(f"  turn {t['i']} @{t['offset']:6.1f}s  q {t['q_len']:4.1f}s  answer {t['robot_stop'] - t['q_len']:4.1f}s  seed {t['seed']}: {t['robot_text'][:150]}")
