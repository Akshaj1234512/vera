"""Make a portable real-stream view with a single independently supplied pre-session voice."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from speech_ai.artifacts import file_digest
from . import streams as ST
from .face_data import atomic_write, audio_path, write_json
from .prepare import load_meta, split_pairs


def build(prepared, voice, voice_source, out, device, tokenizer_dir):
    info = ST.prompt(prepared)
    ST.require_causal_frontend(info)
    ST.validate_voice_wav(voice)
    if out.exists():
        raise FileExistsError(out)
    if info['frontend_device'] != device:
        raise ValueError('Encode the new voice on the same device type as the source cache')
    ids = sorted({fid for split in ('train', 'val', 'test')
                  for _, a, b in split_pairs(prepared, split) for fid in (a, b)})
    if len(ids) != info['participant_count']:
        raise ValueError('Source manifest and prompt metadata disagree on cohort size')
    voice_sha = file_digest(voice)
    source_wavs = {fid: audio_path(prepared, load_meta(prepared, fid)) for fid in ids}
    digests = {fid: file_digest(path) for fid, path in source_wavs.items()}
    if voice_sha in digests.values():
        raise ValueError('The supplied voice is an evaluation or training recording')
    rows = {fid: ST.validated_load(prepared, fid) for fid in ids}
    for fid, row in rows.items():
        if json.loads(str(row['provenance']))['source_audio_sha256'] != digests[fid]:
            raise ValueError(f'{fid}: the recording no longer matches the canonical cache')
    front = ST.RealFrontend(device, tokenizer_dir=tokenizer_dir)
    if front.text_prompt != info['text_prompt']:
        raise ValueError('The source cache uses a different system prompt')
    codes = front.codes(str(voice), normalize=True)
    if codes.shape != (8, 125):
        raise ValueError('Expected the complete 125-frame voice prompt')
    fixed = {'policy': ST.FIXED_VOICE_POLICY, 'source': voice_source, 'frames': codes.shape[1],
             'wav_sha256': voice_sha, 'codes_sha256': ST.voice_code_digest(codes)}
    result = {'source_prompt_sha256': file_digest(prepared / 'streams' / 'prompt.json'),
              'voice_prompt': fixed, 'participants': {}}
    info = {**info, 'role': 'audio-own/text-own/voice-external', 'voice_prompt': fixed}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{out.name}-', dir=out.parent) as name:
        work = Path(name)
        (work / 'streams').mkdir()
        (work / 'meta').mkdir()
        for key in ('parts', 'valid', 'norm.npz', 'manifest.csv', 'splits.json'):
            (work / key).symlink_to(os.path.relpath(prepared / key, out))
        shutil.copyfile(voice, work / 'streams' / ST.FIXED_VOICE_FILE)
        write_json(work / 'streams' / 'prompt.json', info)
        ST.require_fixed_voice(work, info)
        for fid, row in rows.items():
            meta = load_meta(prepared, fid)
            meta['wav_relative'] = os.path.relpath(source_wavs[fid], out)
            meta['wav_sha256'] = digests[fid]
            write_json(work / 'meta' / f'{fid}.json', meta)
            target = work / 'streams' / f'{fid}.npz'
            header = ST._header(work, fid, digests[fid], info)
            atomic_write(target, lambda f: np.savez(f, audio=row['audio'], text=row['text'], voice=codes,
                                                   provenance=np.array(json.dumps(header))))
            checked = ST.validated_load(work, fid)
            if not np.array_equal(checked['audio'], row['audio']) or not np.array_equal(checked['text'], row['text']):
                raise ValueError(f'{fid}: timing-bearing speech inputs changed')
            result['participants'][fid] = {'source_stream_sha256': file_digest(prepared / 'streams' / target.name),
                                           'stream_sha256': file_digest(target), 'frames': len(checked['text'])}
        write_json(work / 'voice-view.json', result)
        work.rename(out)
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--voice', type=Path, required=True, help='10 s native-rate voice WAV acquired independently of the cohort')
    p.add_argument('--voice-source', required=True, help='Provenance of the supplied pre-session voice')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tokenizer-dir', type=Path, required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), required=True)
    a = p.parse_args()
    if a.device == 'cuda':
        import torch

        if torch.cuda.device_count() != 1:
            raise ValueError('Encode with one visible CUDA device')
    result = build(a.prepared, a.voice, a.voice_source, a.out, a.device, a.tokenizer_dir)
    print(json.dumps({**result, 'participants': len(result['participants'])}, indent=2))


if __name__ == '__main__':
    main()
