"""Shared data loading for DyaPlex-lite (head + face motion on G's 21-channel clock).

A "pair" is (agent, partner) from one Seamless conversation. Per 20 Hz frame:
  agent_motion [T, 21], agent_valid [T]     (what we learn to generate)
  partner_motion [T, 21], partner_valid [T] (input)
  agent_speech [T, 769], partner_speech [T, 769]  (HuBERT layer 9 + log RMS; input)
Motion tokens run at 10 Hz (STRIDE = 2 frames).
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
DATA = ROOT / "data"
FEATS = ROOT / "feats"
STRIDE = 2
HEAD = slice(0, 5)     # head yaw/pitch/roll + gaze yaw/pitch
FACE = slice(5, 21)    # 16 action units
SPEECH_DIM = 769
RISHABH = Path("/data/rthakur/vera/data/seamless-motion")


def _stream(folder: Path):
    s = np.load(folder / "stream.npz")
    return s["human"].astype(np.float32), (s["human_valid"] > 0.5).astype(np.float32)


def _speech(name: str, n: int) -> np.ndarray:
    out = np.zeros((n, SPEECH_DIM), np.float32)
    f = FEATS / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        x = np.concatenate([z["speech"].astype(np.float32), z["rms"][:, None]], 1)
        out[:min(n, len(x))] = x[:n]
    return out


def pairs(split: str, with_speech: bool = True) -> list[dict]:
    """split: 'train' (our download), 'dev'/'test' (Rishabh's held-out people)."""
    if split == "train":
        root, index = DATA / "train", json.loads((DATA / "train" / "streams.json").read_text())["streams"]
    else:
        root = RISHABH / f"naturalistic-{split}"
        index = json.loads((root / "streams.json").read_text())["streams"]
    out = []
    for row in index:
        a, p = root / row["agent"], root / row["partner"]
        if not (a / "stream.npz").exists() or not (p / "stream.npz").exists():
            continue
        am, av = _stream(a)
        pm, pv = _stream(p)
        n = min(len(am), len(pm))
        n -= n % STRIDE
        if n < 400:          # need at least 20 s for training windows
            continue
        item = {"name": row["agent"], "partner": row["partner"], "session": row["session"],
                "agent_motion": am[:n], "agent_valid": av[:n], "partner_motion": pm[:n], "partner_valid": pv[:n]}
        if with_speech:
            item["agent_speech"] = _speech(row["agent"], n)
            item["partner_speech"] = _speech(row["partner"], n)
        out.append(item)
    return out


def audio_folders(split: str) -> list[Path]:
    root = DATA / "train" if split == "train" else RISHABH / f"naturalistic-{split}"
    return sorted(p for p in root.glob("V00_*") if (p / "audio-16k.wav").exists())
