"""Portable cohort and face-only token cache for the FAU/jaw codec."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave

import numpy as np

from speech_ai.artifacts import file_digest
from . import config as C
from .layout import FACE, LAYOUTS, in_band
from .prepare import has_part, load_meta, load_norm, load_part, load_valid, split_pairs

FAU = 'standin_seamless_fau_not_spectre_flame'


def normalize_face_frames(frames, valid, norm):
    x = (np.asarray(frames, dtype=np.float32) - norm['mean']) / norm['std']
    x[~valid] = 0  # keep invalid observations on the same frame grid
    return x


def atomic_write(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            write(tmp)
            tmp.flush()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda f: f.write((json.dumps(value, indent=2) + '\n').encode()))


def audio_path(prepared, meta):
    if 'wav_relative' in meta:
        return (prepared / meta['wav_relative']).resolve()
    return Path(meta['wav']).resolve()


def cohort(prepared, suite, audio_root, out):
    """Build a view referencing the transferred features without rewriting them."""
    import os

    index = json.loads(suite.read_text())
    if file_digest(prepared / 'manifest.csv') != index['source_manifest_sha256']:
        raise ValueError('Suite does not match source manifest')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('parts', 'valid', 'norm.npz'):
        (out / name).symlink_to(os.path.relpath(prepared / name, out), target_is_directory=name != 'norm.npz')
    (out / 'meta').mkdir()
    by_pair = {item['pair']: item for item in index['pairs']}
    with (prepared / 'manifest.csv').open() as f:
        read = csv.DictReader(f)
        rows = [r for r in read if r['pair'] in by_pair]
    with (out / 'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=read.fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    splits = {s: [r['pair'] for r in rows if r['split'] == s] for s in ('train', 'val', 'test')}
    write_json(out / 'splits.json', {**splits, 'test330': splits['test']})
    manifest = {'suite_sha256': file_digest(suite), 'participants': {}}
    for row in rows:
        for role in ('a', 'b'):
            fid = row[role]
            wav = audio_root / fid / 'audio-16k.wav'
            meta = load_meta(prepared, fid)
            with wave.open(str(wav), 'rb') as f:
                duration = f.getnframes() / f.getframerate()
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                    raise ValueError(f'{fid}: expected mono 16 kHz PCM16')
            if abs(duration - meta['frames25'] / C.MOTION_FPS) > 0.08:
                raise ValueError(f'{fid}: audio and motion differ by more than one token interval')
            if meta['stats']['face_source'] != FAU:
                raise ValueError(f'{fid}: incompatible face representation')
            meta['wav_relative'] = os.path.relpath(wav, out)
            meta['wav_sha256'] = file_digest(wav)
            write_json(out / 'meta' / f'{fid}.json', meta)
            valid = load_valid(prepared, fid)['face']
            tw = valid[:2 * (len(valid) // 2)].reshape(-1, 2).all(1)
            windows = np.convolve(tw, np.ones(20, dtype=int), mode='valid')
            manifest['participants'][fid] = {'duration_s': duration, 'split': row['split'], 'wav': meta['wav_relative'],
                                            'wav_sha256': meta['wav_sha256'], 'valid_frames25': int(valid.sum()),
                                            'usable_full_20_token_windows': int((windows == 20).sum()),
                                            'word_count': len(meta['words']), 'vad_segments': len(meta['vad'])}
    hashes = [m['wav_sha256'] for m in manifest['participants'].values()]
    if len(hashes) != len(set(hashes)):
        raise ValueError('Duplicate PCM recordings in selected cohort')
    write_json(out / 'cohort.json', manifest)
    return manifest


def tokenize(prepared, codec_dir, out, device, layout='face-v1'):
    """Encode every participant with the causal codecs of a compact layout: face-v1 (4 FAU/jaw codes) or
    head-face-v1 (2 neck/head codes, which become robot neck posture, then the 4 face codes)."""
    import torch
    from .codec_train import load_codecs

    spec = LAYOUTS[layout]
    if spec.parts not in (('face',), ('head', 'face')):
        raise ValueError(f'{layout}: not a compact face layout')
    models = load_codecs(codec_dir, device, spec.parts)
    for part, model in models.items():
        if (model.cfg.causal, model.cfg.down_t, model.cfg.stride_t, model.cfg.nb_code) != (True, 1, 2, C.CODEBOOK_SIZE):
            raise ValueError(f'{layout} requires causal stride-2 RVQ codecs with 1024 codes per stage ({part})')
    out.mkdir(parents=True, exist_ok=True)
    norms = load_norm(prepared)
    info = {'layout': layout, 'source': FAU, 'codec_sha256': file_digest(codec_dir / 'face.pt'),
            'norm_sha256': file_digest(prepared / 'norm.npz'), 'participants': {}}
    if 'head' in spec.parts:
        info['head_codec_sha256'] = file_digest(codec_dir / 'head.pt')
    for split in ('train', 'val', 'test'):
        for _, a, b in split_pairs(prepared, split):
            for fid in (a, b):
                if load_meta(prepared, fid)['stats']['face_source'] != FAU:
                    raise ValueError(f'{fid}: expected the FAU/jaw proxy')
                valid_all = load_valid(prepared, fid)
                blocks = []
                for part in spec.parts:
                    raw = load_part(prepared, part, fid, mmap=False)
                    raw = raw[:2 * (len(raw) // 2)]
                    valid = (valid_all['face'] if part == 'face' else valid_all['body'] & valid_all['face'])[:len(raw)]
                    if part == 'head' and not has_part(prepared, 'head', fid):
                        valid = np.zeros_like(valid)          # no gaze: neutral input, never a training target
                        info.setdefault('head_without_gaze', []).append(fid)
                    x = normalize_face_frames(raw, valid, norms[part])
                    enc = models[part].encode(torch.as_tensor(x[None], device=device))[0].cpu().numpy()
                    if len(enc) * 2 != len(x):
                        raise ValueError(f'{fid}: {part} codec output length differs from its input')
                    blocks.append(enc + C.PART_BAND[part])
                frames = min(len(b) for b in blocks)
                codes = np.concatenate([b[:frames] for b in blocks], axis=1)
                if not in_band(codes, spec):
                    raise ValueError(f'{fid}: invalid codec output shape or band')
                target = out / f'{fid}.npy'
                atomic_write(target, lambda f: np.save(f, codes.astype(np.uint16)))
                info['participants'][fid] = {'frames': len(codes), 'sha256': file_digest(target)}
    write_json(out / 'tokens.json', info)
    return info
