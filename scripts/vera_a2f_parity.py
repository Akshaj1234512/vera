"""Capture pinned A2F geometry and compute CPU/CUDA numerical parity."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nvidia-audio2face-audio2emotion'))
from a2f import Audio2Face3D, load_audio


def compare(a, b):
    d = np.abs(a.astype(np.float64) - b)
    return {'shape': list(a.shape), 'mae': float(d.mean()), 'max_abs': float(d.max()),
            'p99_abs': float(np.percentile(d, 99)), 'finite': bool(np.isfinite(d).all())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audio', type=Path)
    p.add_argument('--provider', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--compare', type=Path, nargs=2)
    p.add_argument('--rig-runs', type=Path, nargs=2)
    a = p.parse_args()
    if a.compare:
        with np.load(a.compare[0]) as cpu, np.load(a.compare[1]) as cuda:
            result = {'raw': {k: compare(cpu[k], cuda[k]) for k in ('geometry', 'jaw_transform', 'eyes_deg')}}
        if a.rig_runs:
            c, g = a.rig_runs
            with np.load(c/'control.npz') as cc, np.load(g/'control.npz') as gc:
                result['command_q'] = compare(cc['commanded_q'], gc['commanded_q'])
                result['motion_frame_availability_equal'] = bool(np.array_equal(cc['face_available'],gc['face_available']))
            with np.load(c/'simulation.npz') as cs, np.load(g/'simulation.npz') as gs:
                result['realized_q'] = compare(cs['realized_q'], gs['realized_q'])
                result['lip_aperture_m'] = compare(cs['lip_aperture_m'], gs['lip_aperture_m'])
        a.out.write_text(json.dumps(result, indent=2) + '\n')
        return
    model = Audio2Face3D('Claire', provider=a.provider, threads=4)
    audio = load_audio(a.audio)[:24000]
    raw, timing = model.run_network(audio, seed=0)
    out = model.postprocess(raw, timing)
    np.savez(a.out, geometry=raw, jaw_transform=out.jaw, eyes_deg=out.eyes)
    session = model.session
    names = lambda nodes: [{'name': x.name, 'type': x.type, 'shape': x.shape} for x in nodes]
    a.out.with_suffix('.json').write_text(json.dumps({'inputs': names(session.get_inputs()), 'outputs': names(session.get_outputs()),
                          'provider':a.provider, 'placement':getattr(session,'placement',None), 'session_load_s':model.load_s,
                          'rate':model.rate, 'fps':model.fps}, indent=2) + '\n')


if __name__ == '__main__':
    main()
