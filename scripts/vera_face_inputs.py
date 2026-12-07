"""Recreate the scripted interruption diagnostic and the continuous stress replay inputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'nvidia-audio2face-audio2emotion'))
from a2f import load_audio

SR = 16000


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--audio-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    neutral, anger = (load_audio(a.audio_root / 'samples' / n) for n in ('Claire_neutral.wav','Claire_anger.wav'))
    robot = np.zeros(12 * SR)
    partner = np.zeros_like(robot)
    for start, seconds, source, dest in [(1,2.8,neutral,robot), (4.4,2.3,anger,robot), (7.2,2.5,neutral,robot),
                                         (.5,1.5,anger,partner), (2.6,3.1,neutral,partner), (8.5,1.2,anger,partner),
                                         (10,1.5,neutral,partner)]:
        lo, n = int(start * SR), int(seconds * SR)
        dest[lo:lo+n] = source[:n]
    robot[10*SR:11*SR] = np.random.default_rng(0).normal(0, .001, SR)
    for name, data in [('own', robot), ('partner', partner)]:
        sf.write(a.out / f'diagnostic-{name}.wav', data, SR)
    chains = [[], []]
    for pair in json.loads(a.suite.read_text())['pairs']:
        if pair['split'] != 'test':
            continue
        w = pair['windows'][0]
        lo, hi = int(w['start_s']*SR), int((w['start_s']+w['seconds'])*SR)
        for fid, chain in zip(pair['role_orders'][0], chains):
            x = load_audio(a.audio_root / fid / 'audio-16k.wav')[lo:hi]
            chain.extend((np.clip(x * 10**(24/20), -1, 1), np.zeros(2*SR,np.float32)))
    for name, chain in zip(('own','partner'), chains):
        sf.write(a.out / f'sustained-{name}.wav', np.concatenate(chain), SR)


if __name__ == '__main__':
    main()
