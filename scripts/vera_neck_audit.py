"""Neck (head posture) metrics for finished frozen-suite arms, against each participant's recorded head.

Recomputes ``vera_face_suite.phase_metrics`` (which now includes neck range, speed and correlation with the
person's SMPL-H head posture) on existing arm folders, so arms run before the neck metrics existed can be compared
without re-running them. Prints and writes one row per arm: conversation means for speaking and listening.

  python scripts/vera_neck_audit.py --prepared P --audio-root A --out neck.json ARM_DIR [ARM_DIR ...]
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vera_face_suite import SR, load_audio, phase_metrics  # noqa: E402

KEYS = ('realized_neck_yaw_deg_p5_p95', 'realized_neck_pitch_deg_p5_p95', 'realized_neck_speed_deg_s',
        'human_neck_yaw_deg_p5_p95', 'human_neck_pitch_deg_p5_p95', 'neck_yaw_vs_human_r', 'neck_pitch_vs_human_r',
        'realized_jaw_deg_p95', 'realized_jaw_vs_fau_jaw_drop_r')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('arms', nargs='+', type=Path)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--audio-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    table = {}
    for arm in a.arms:
        rows = json.loads((arm / 'per-role.json').read_text())
        per_pair = {}
        for r in rows:
            start = r['start_s']
            with np.load(arm / r['agent'] / 'control.npz') as c:
                seconds = float(c['time_s'][-1] - float(c['hold_s'])) + 1
            lo, hi = int(start * SR), int((start + seconds) * SR)
            own = np.clip(load_audio(a.audio_root / r['agent'] / 'audio-16k.wav')[lo:hi] * 10 ** (24 / 20), -1, 1)
            phases, _ = phase_metrics(arm / r['agent'], a.prepared, own, r['agent'], r['partner'], start)
            for phase in ('speaking', 'listening'):
                for k in KEYS:
                    v = phases.get(phase, {}).get(k)
                    if v is not None:
                        per_pair.setdefault((phase, k), {}).setdefault(r['pair'], []).append(v)
        table[arm.name] = {f'{phase}.{k}': float(np.mean([np.mean(v) for v in pairs.values()]))
                           for (phase, k), pairs in per_pair.items()}
    a.out.write_text(json.dumps(table, indent=2) + '\n')
    cols = [('speaking', 'realized_neck_yaw_deg_p5_p95', 'yaw°'), ('speaking', 'realized_neck_pitch_deg_p5_p95', 'pitch°'),
            ('speaking', 'neck_yaw_vs_human_r', 'r yaw'), ('speaking', 'neck_pitch_vs_human_r', 'r pitch'),
            ('listening', 'realized_neck_yaw_deg_p5_p95', 'L yaw°'), ('listening', 'realized_neck_pitch_deg_p5_p95', 'L pitch°'),
            ('listening', 'neck_yaw_vs_human_r', 'L r yaw'), ('listening', 'neck_pitch_vs_human_r', 'L r pitch'),
            ('speaking', 'realized_jaw_vs_fau_jaw_drop_r', 'jaw r')]
    print(f"{'arm':38s}" + ''.join(f'{c[2]:>9s}' for c in cols))
    for name, row in table.items():
        print(f'{name:38s}' + ''.join(f"{row.get(f'{ph}.{k}', float('nan')):9.2f}" for ph, k, _ in cols))


if __name__ == '__main__':
    main()
