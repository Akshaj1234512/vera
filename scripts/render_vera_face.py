"""Render a short slice of saved physical-unit VERA commands with its playback audio."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'nvidia-audio2face-audio2emotion')]
from rig import Rig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--seconds', type=float, default=5)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--size', type=int, default=160)
    p.add_argument('--no-shadows', action='store_true')
    p.add_argument('--no-reflections', action='store_true')
    a = p.parse_args()
    with np.load(a.run / 'control.npz') as trace:
        clock, commands = trace['time_s'], trace['commanded_q']
    if len(clock) < 2 or clock[0] != 0 or clock[1] <= 0 or not np.allclose(clock, np.arange(len(clock)) * clock[1]):
        p.error('The saved controls need a uniform, session-relative clock starting at zero')
    fps = 1 / clock[1]
    first = round(a.start * fps)
    q = commands[first:first + round(a.seconds * fps)]
    if first < 0 or not len(q):
        p.error('Requested time window has no commands')
    wav = a.run / 'playback.wav'
    audio, sr = sf.read(wav if wav.exists() else a.run / 'duplex.wav', always_2d=True)
    start, end = round(first * sr / fps), round((first + len(q)) * sr / fps)
    tail = min(first, round(0.3 * fps))
    preroll = commands[first - tail:first]
    a.out.mkdir(exist_ok=False, parents=True)
    movie_s = np.ceil((len(q) + tail) * 20 / fps - 1e-9) / 20
    window = audio[start:end]
    lead = round(tail * sr / fps)
    sf.write(a.out / 'mix.wav', np.pad(window, ((lead, round(movie_s * sr) - lead - len(window)), (0, 0))), sr)
    t0 = time.perf_counter()
    rig = Rig()
    with TemporaryDirectory(dir=a.out, prefix='.mux-') as tmp:
        silent = Path(tmp) / 'silent.mp4'
        rig.simulate(np.vstack((preroll, q)), fps, video=silent, size=a.size, render_fps=20,
                     shadows=not a.no_shadows, reflections=not a.no_reflections)
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(silent), '-i', str(a.out / 'mix.wav'),
                        '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-movflags', '+faststart',
                        str(a.out / 'replay.mp4')], check=True)
    (a.out/'render.json').write_text(json.dumps({'source':str(a.run), 'source_start_s':first/fps,'duration_s':len(q)/fps,
                                                'command_rate_hz':fps, 'muted_preroll_s':tail/fps,
                                                'render_s':time.perf_counter()-t0}, indent=2)+'\n')


if __name__ == '__main__':
    main()
