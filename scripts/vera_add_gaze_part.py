"""Add eye gaze to prepared DyaPlex features: <prepared>/parts/gaze/<file_id>.npy, [frames25, 2] float32.

Gaze is the G/R teacher's gaze_yaw/gaze_pitch (``speech_ai.human.seamless_to_human``: Seamless movement_v4 gaze
encodings centered on the person's session median, scaled by 2.5 standard deviations, clipped to [-1, 1]),
resampled from 30 Hz to the prepared 25 fps clock with the same linear resampler ``dyaplex.data`` uses. Invalid
frames are 0. The ``head`` part (neck + head rotations + gaze) reads these files.

  python scripts/vera_add_gaze_part.py data/dyaplex-laptop/prepared --seamless data/seamless-motion/dyaplex-laptop
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dyaplex import config as C  # noqa: E402
from dyaplex.rotations import resample_linear  # noqa: E402
from speech_ai.artifacts import file_digest  # noqa: E402


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('prepared', type=Path)
    p.add_argument('--seamless', type=Path, required=True, help='per-participant folders holding teacher.npz')
    a = p.parse_args()
    out = a.prepared / 'parts' / 'gaze'
    out.mkdir(parents=True, exist_ok=True)
    report = {'source': 'seamless movement_v4 gaze via speech_ai.human teacher (gaze_yaw, gaze_pitch)',
              'gaze_yaw_sign': 'unverified', 'participants': {}}
    for meta_path in sorted((a.prepared / 'meta').glob('*.json')):
        fid = meta_path.stem
        meta = json.loads(meta_path.read_text())
        teacher = a.seamless / fid / 'teacher.npz'
        if not teacher.exists():
            report['participants'][fid] = {'missing': True}
            continue
        with np.load(teacher) as z:
            ch = [str(c) for c in z['channels']]
            gaze30 = z['human'][:, [ch.index('gaze_yaw'), ch.index('gaze_pitch')]].astype(np.float64)
            ok30 = z['human_valid'].astype(np.float64)
        if len(gaze30) != meta['stats']['frames_30']:
            raise ValueError(f'{fid}: teacher has {len(gaze30)} frames, prepared source had {meta["stats"]["frames_30"]}')
        t25 = meta['frames25']
        gaze = resample_linear(gaze30, C.SEAMLESS_FPS, C.MOTION_FPS)[:t25]
        ok = resample_linear(ok30[:, None], C.SEAMLESS_FPS, C.MOTION_FPS)[:t25, 0] > 0.999
        if len(gaze) != t25:
            raise ValueError(f'{fid}: resampled gaze has {len(gaze)} frames, expected {t25}')
        gaze[~ok] = 0
        np.save(out / f'{fid}.npy', gaze.astype(np.float32))
        report['participants'][fid] = {'frames25': t25, 'valid_fraction': float(ok.mean()),
                                       'sha256': file_digest(out / f'{fid}.npy')}
    (out / 'gaze.json').write_text(json.dumps(report, indent=2) + '\n')
    done = [r for r in report['participants'].values() if 'sha256' in r]
    print(json.dumps({'written': len(done), 'missing': len(report['participants']) - len(done),
                      'mean_valid': float(np.mean([r['valid_fraction'] for r in done]))}))


if __name__ == '__main__':
    main()
