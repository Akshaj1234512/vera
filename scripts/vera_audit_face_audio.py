"""Verify official paired audio against the archived FAU clock and build a portable cohort."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex.config import MOTION_FPS
from dyaplex.face_data import cohort, write_json
from dyaplex.prepare import load_meta
from speech_ai.artifacts import file_digest


def release_pcm_digest(path):
    """Hash a local FFmpeg resample without creating a second large WAV."""
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', '16000',
               '-c:a', 'pcm_s16le', '-f', 's16le', 'pipe:1']
    digest = hashlib.sha256()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        for block in iter(lambda: process.stdout.read(2**20), b''):
            digest.update(block)
        if process.wait() != 0:
            raise ValueError(f'{path}: FFmpeg could not reproduce mono PCM')
    return digest.hexdigest()


def audit(prepared, audio, fid, remote):
    meta = load_meta(prepared, fid)
    source, mono = [audio / fid / name for name in ('audio-original.wav', 'audio-16k.wav')]
    master = sf.info(source)
    if (master.samplerate, master.channels, master.subtype) != (48000, 1, 'FLOAT'):
        raise ValueError(f'{fid}: changed release WAV format')
    if remote is not None and source.stat().st_size != remote['bytes']:
        raise ValueError(f'{fid}: source differs from the official audio size')
    pcm = hashlib.sha256()
    squares = clipped = n = 0
    with sf.SoundFile(mono) as dest:
        if (dest.samplerate, dest.channels, dest.subtype) != (16000, 1, 'PCM_16'):
            raise ValueError(f'{fid}: invalid prepared mono PCM format')
        for block in dest.blocks(blocksize=65536, dtype='int16'):
            pcm.update(block.astype('<i2', copy=False).tobytes())
            x = block.astype(np.float64) / 32768
            squares += np.dot(x, x)
            clipped += np.count_nonzero(np.abs(x) >= 32767 / 32768)
            n += len(block)
        if n != dest.frames or n < 1:
            raise ValueError(f'{fid}: incomplete prepared PCM')
    seconds = n / 16000
    archive_delta = seconds - meta['frames25'] / MOTION_FPS
    source_delta = seconds - master.frames / master.samplerate
    if abs(source_delta) > 1 / 16000 + 1e-9 or abs(archive_delta) > .08 + 1e-9 or squares == 0:
        raise ValueError(f'{fid}: recording is silent or off the archived audio/motion clock')
    if release_pcm_digest(source) != pcm.hexdigest():
        raise ValueError(f'{fid}: prepared audio differs from a fresh release WAV resample')
    words = np.asarray([onset for onset, _ in meta['words']], dtype=float)
    vad = np.asarray(meta['vad'], dtype=float).reshape(-1, 2)
    if not np.isfinite(words).all() or not np.isfinite(vad).all() or np.any(vad[:, 0] > vad[:, 1]):
        raise ValueError(f'{fid}: malformed prepared VAD or word timing')
    voice = meta['voice_clip_start_s']
    if not 0 <= voice <= seconds or voice + 10 > seconds + .08:
        raise ValueError(f'{fid}: archived 10 s voice clip is outside the recording')
    return {'audio_s': seconds, 'pcm_sha256': pcm.hexdigest(), 'fresh_resample_exact': True, 'wav_sha256': file_digest(mono),
            'source_sha256': file_digest(source), 'source_bytes': source.stat().st_size,
            'mono_bytes': mono.stat().st_size, 'archive_clock_delta_s': archive_delta,
            'resampled_duration_delta_s': source_delta, 'rms_dbfs': float(10 * np.log10(squares / n)),
            'clipped_sample_fraction': int(clipped) / n, 'word_count': len(words),
            'word_onsets_outside_audio': int(((words < 0) | (words >= seconds)).sum()),
            'word_onsets_out_of_order': int((np.diff(words) < 0).sum()),
            'vad_segments': len(vad), 'vad_intervals_crossing_audio': int(((vad[:, 0] < 0) | (vad[:, 1] > seconds)).sum()),
            'voice_start_s': voice, 'archived_voice_own_speech_s': meta['voice_own_speech']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--frozen-suite', type=Path, required=True)
    p.add_argument('--audio-root', type=Path, required=True)
    p.add_argument('--audio-plan', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cohort-out', type=Path)
    p.add_argument('--pair', action='append', help='Audit only selected IDs before the full acquisition')
    a = p.parse_args()
    if a.out.exists() or (a.cohort_out and a.pair):
        p.error('Use a fresh report path and audit all pairs when building a cohort')
    suite, frozen, plan = [json.loads(path.read_text()) for path in (a.suite, a.frozen_suite, a.audio_plan)]
    if (suite['expansion']['parent_suite_sha256'] != file_digest(a.frozen_suite)
            or plan['suite_sha256'] != file_digest(a.suite)
            or frozen['pairs'] != suite['pairs'][:len(frozen['pairs'])]
            or any(x['split'] == 'test' for x in suite['pairs'][len(frozen['pairs']):])):
        raise ValueError('The original frozen inputs must be preserved in the expansion')
    remote = {row['fid']: row for row in plan['files']}
    rows = [row for row in suite['pairs'] if a.pair is None or row['pair'] in a.pair]
    if not rows or (a.pair is not None and set(a.pair) != {row['pair'] for row in rows}):
        p.error('Selected pair is unavailable')
    checked = {fid: audit(a.prepared, a.audio_root, fid, remote.get(fid)) for row in rows for fid in row['participants']}
    if len({x['pcm_sha256'] for x in checked.values()}) != len(checked):
        raise ValueError('Duplicate decoded PCM in the selected recordings')
    report = {'parent_suite_sha256': file_digest(a.frozen_suite), 'suite_sha256': file_digest(a.suite),
              'license': 'Seamless Interaction, Meta, CC BY-NC 4.0', 'verified_frozen_pairs_intact': True,
              'pairs': [row['pair'] for row in rows], 'recordings': checked,
              'source_bytes': sum(x['source_bytes'] for x in checked.values()),
              'mono_bytes': sum(x['mono_bytes'] for x in checked.values())}
    if a.cohort_out:
        cohort(a.prepared, a.suite, a.audio_root, a.cohort_out)
        report['cohort'] = str(a.cohort_out)
    write_json(a.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'recordings'}, indent=2))


if __name__ == '__main__':
    main()
