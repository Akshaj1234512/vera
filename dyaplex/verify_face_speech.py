"""Check released Mimi framing and optional frozen LM taps on one prepared pair."""
import argparse
import json
import math
from pathlib import Path
import time
import wave

import numpy as np
import torch

from . import config as C
from . import speech as S
from . import streams as ST
from .face_data import audio_path, write_json
from .pcm_resample import CAUSAL_RESAMPLER, UPSTREAM_RESAMPLER, causal_resample
from .prepare import best_voice_window, load_meta, split_pairs
from .train_tower import speech_lm
from .vendor import PERSONAPLEX_CHECKPOINT, verify
from speech_ai.artifacts import file_digest


def resample_clock(wav, frames, target_rate):
    import sphn

    source, source_rate = sphn.read(str(wav))
    cut = round(frames * source_rate / C.TOKEN_HZ)
    target_cut = round(frames * target_rate / C.TOKEN_HZ)
    if cut >= source.shape[-1]:
        raise ValueError(f'{wav}: clip is too short for the PCM prefix audit')
    padded = source[:, :cut + 4 * source_rate // 25]
    prefix = causal_resample(padded[:, :cut], source_rate, target_rate)
    extended = causal_resample(padded, source_rate, target_rate)
    if prefix.shape[-1] != target_cut or not np.array_equal(prefix, extended[:, :target_cut]):
        raise ValueError(f'{wav}: resampled PCM depends on samples beyond a complete Mimi frame')
    signal = np.zeros_like(padded)
    signal[0, cut] = 1
    a = causal_resample(signal, source_rate, target_rate)[0]
    b = sphn.resample(signal, src_sample_rate=source_rate, dst_sample_rate=target_rate)[0]
    return {'source_rate': source_rate, 'input_prefix_samples': cut, 'output_prefix_samples': target_cut,
            'causal_peak_delay_ms': 1000 * (int(np.argmax(np.abs(a))) - target_cut) / target_rate,
            'upstream_peak_delay_ms': 1000 * (int(np.argmax(np.abs(b))) - target_cut) / target_rate,
            'upstream_peak_before_impulse': float(np.max(np.abs(b[:target_cut]))) if target_cut else 0.0}


def audit_streams(prepared, front, info, fixed_voice):
    from moshi.models.lm import normalize_audio

    voice_seconds = C.REFERENCE['speech'].voice_prompt_s
    external = normalize_audio(front.load_pcm(str(fixed_voice), front.sr)[0], front.sr, -24.0) if fixed_voice else None
    result = {}
    for split in ('train', 'val', 'test'):
        recordings = []
        for pair, a, b in split_pairs(prepared, split):
            for fid in (a, b):
                meta = load_meta(prepared, fid)
                row = ST.validated_load(prepared, fid)
                wav = audio_path(prepared, meta)
                if file_digest(wav) != meta['wav_sha256']:
                    raise ValueError(f'{fid}: source WAV digest differs from portable metadata')
                with wave.open(str(wav), 'rb') as audio:
                    seconds = audio.getnframes() / audio.getframerate()
                frames = row['audio'].shape[1]
                pcm = front.load_pcm(str(wav), front.sr)
                resampled = pcm.shape[-1]
                if (frames != math.ceil(resampled / front.frame) or abs(frames - meta['tokens']) > 1
                        or row['voice'].shape[1] != voice_seconds * C.TOKEN_HZ):
                    raise ValueError(f'{fid}: WAV, token or voice duration differs from the pilot clock')
                start, own_speech = None, None
                voice = external
                if voice is None:
                    start, own_speech = meta['voice_clip_start_s'], meta['voice_own_speech']
                    if start < 0 or start + voice_seconds > seconds:
                        raise ValueError(f'{fid}: voice clock is outside the input clip')
                    selection = best_voice_window(meta['vad'], seconds)
                    if not np.allclose(selection, (start, own_speech), atol=1e-9, rtol=0):
                        raise ValueError(f'{fid}: the archived voice selection does not match its VAD')
                    lo = int(start * front.sr)
                    voice = normalize_audio(pcm[0, lo:lo + int(voice_seconds * front.sr)], front.sr, -24.0)
                if not np.isfinite(voice).all():
                    raise ValueError(f'{fid}: normalized prompt PCM is nonfinite')
                words = [tuple(w) for w in meta['words']]
                cutoff = frames // 2
                visible = [(t, w) for t, w in words if t <= (cutoff - 1) / C.TOKEN_HZ]
                prefix = S.inner_monologue(visible, front.tokenize, cutoff, causal_epad=True)
                if not np.array_equal(prefix, row['text'][:cutoff]):
                    raise ValueError(f'{fid}: transcript prefix consumes future annotations')
                expected = S.inner_monologue(words, front.tokenize, frames, causal_epad=True)
                if not np.array_equal(expected, row['text']):
                    raise ValueError(f'{fid}: transcript tokenization differs from the stream')
                path = prepared / 'streams' / f'{fid}.npz'
                recordings.append({'pair': pair, 'recording': fid, 'duration_s': seconds,
                                   'audio_frames': frames, 'motion_tokens': meta['tokens'],
                                   'speech_frames_beyond_motion': max(0, frames - meta['tokens']),
                                   'resampled_samples': resampled,
                                   'word_count': len(words), 'voice_start_s': start,
                                   'voice_own_speech': own_speech,
                                   'voice_peak_after_normalization': float(np.max(abs(voice))),
                                   'voice_samples_above_unit': int((abs(voice) > 1).sum()),
                                   'stream_sha256': file_digest(path),
                                   'source_wav_sha256': meta['wav_sha256']})
        result[split] = {'complete_pairs': len(recordings) // 2, 'complete_role_orders': len(recordings),
                         'recording_duration_s': sum(r['duration_s'] for r in recordings),
                         'audio_frames': sum(r['audio_frames'] for r in recordings), 'recordings': recordings}
    if sum(r['complete_role_orders'] for r in result.values()) != info['participant_count']:
        raise ValueError('Prompt metadata count differs from the audited participant count')
    return result


@torch.no_grad()
def verify_runtime_voice(front, path, expected):
    """Use LMGen's streaming voice preparation with real Mimi and a CPU LM fixture."""
    fixture = S.build_lm(C.TINY['speech'], seed=0)
    gen = S.LMGen(fixture, device='cpu', sample_rate=front.sr, frame_rate=C.TOKEN_HZ,
                  audio_silence_frame_cnt=C.REFERENCE['speech'].silence_frames)
    gen.load_voice_prompt(str(path))
    with front.mimi.streaming(1):
        voice = np.concatenate([x[0, :8].cpu().numpy() for x in gen._encode_voice_prompt_frames(front.mimi)], axis=1)
    if voice.shape != expected.shape or not np.array_equal(voice, expected):
        raise ValueError('LMGen voice preprocessing and the canonical fixed voice differ')
    return {'matched_codes': int(voice.size), 'sha256': ST.voice_code_digest(voice), 'lm': 'CPU architecture fixture'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--participant', nargs=2, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--tokenizer-dir', type=Path)
    p.add_argument('--tokenizers-only', action='store_true', help='verify released Mimi/text inputs without loading the gated LM')
    p.add_argument('--audit-cohort', action='store_true', help='require and audit canonical streams for every prepared pair')
    p.add_argument('--max-relative-l2', type=float, default=.03,
                   help='maximum forced/streaming state error on an aligned role')
    a = p.parse_args()
    begin = time.perf_counter()
    device = torch.device(a.device)
    if device.type == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Real verification requires one masked CUDA device')
    assets = verify()
    info = ST.prompt(a.prepared)
    fixed_voice = None
    if 'voice_prompt' in info or not a.tokenizers_only:
        ST.require_causal_frontend(info)
        fixed_voice = ST.require_fixed_voice(a.prepared, info)
    resampler = info.get('audio_resampler', UPSTREAM_RESAMPLER)
    front = ST.RealFrontend(a.device, tokenizer_dir=a.tokenizer_dir, upstream_resample=resampler == UPSTREAM_RESAMPLER)
    if (info['mode'] != 'real' or info['mimi_batch'] or info['text_prompt'] != front.text_prompt
            or info.get('tokenizer_assets', front.tokenizer_assets) != front.tokenizer_assets
            or resampler != front.resampler):
        raise ValueError('Verification requires canonical incremental inputs and matching text prompt')
    frames = 16
    sr = front.sr
    rows = [ST.validated_load(a.prepared, fid) for fid in a.participant]
    framing_s = (frames * front.frame - 17) / sr
    mimi = {}
    if (sr, front.frame) != (24000, 1920):
        raise ValueError('Released Mimi sample rate or frame size differs from the pilot clock')
    for fid, row in zip(a.participant, rows):
        meta = load_meta(a.prepared, fid)
        wav = audio_path(a.prepared, meta)
        voice_wav = fixed_voice or wav
        voice_start = 0 if fixed_voice else meta['voice_clip_start_s']
        front.batch = False
        pcm = front.codes(str(wav), seconds=framing_s)
        full = front.codes(str(wav), seconds=frames * front.frame / sr)
        voice = front.codes(str(voice_wav), start_s=voice_start, seconds=C.REFERENCE['speech'].voice_prompt_s,
                            normalize=True)
        front.batch = True
        batch = front.codes(str(wav), seconds=framing_s)
        voice_batch = front.codes(str(voice_wav), start_s=voice_start, seconds=C.REFERENCE['speech'].voice_prompt_s,
                                 normalize=True)
        if pcm.shape != batch.shape or pcm.shape != (8, frames):
            raise ValueError(f'{fid}: Mimi end padding/frame count differs from the stream clock')
        if not np.array_equal(pcm[:, :-1], row['audio'][:, :frames-1]):
            raise ValueError(f'{fid}: the canonical Mimi cache fails a fresh incremental prefix check')
        if full.shape != pcm.shape or not np.array_equal(pcm[:, :-1], full[:, :-1]) or not np.array_equal(voice, row['voice']):
            raise ValueError(f'{fid}: Mimi prefix or fresh voice prompt disagrees')
        mimi[fid] = {'frames': frames, 'batch_vs_incremental_fraction': float((pcm == batch).mean()),
                     'complete_prefix_codes_equal': int(pcm[:, :-1].size), 'voice_codes_equal': int(voice.size),
                     'voice_batch_vs_incremental_fraction': float((voice == voice_batch).mean()),
                     'crop_duration_s': framing_s}
        if front.resampler == CAUSAL_RESAMPLER:
            mimi[fid]['pcm_clock'] = resample_clock(wav, frames, sr)
    prompt = front.text_prompt
    result = {'source':PERSONAPLEX_CHECKPOINT, 'pins':assets, 'torch':torch.__version__, 'device':str(device),
              'mimi':mimi, 'mimi_frozen':not any(p.requires_grad for p in front.mimi.parameters()),
              'sample_rate':sr, 'samples_per_frame':front.frame, 'text_prompt_token_count':len(prompt),
              'audio_resampler':front.resampler, 'cache_frontend_device':info.get('frontend_device'),
              'tokenizer_assets':front.tokenizer_assets, 'prompt_sha256':file_digest(a.prepared / 'streams' / 'prompt.json'),
              'prepared_manifest_sha256':file_digest(a.prepared / 'manifest.csv')}
    if fixed_voice:
        result['voice_prompt'] = info['voice_prompt']
        result['runtime_voice_parity'] = verify_runtime_voice(front, fixed_voice, rows[0]['voice'])
    if a.audit_cohort:
        result['splits'] = audit_streams(a.prepared, front, info, fixed_voice)
    if a.tokenizers_only:
        result['elapsed_s'] = time.perf_counter() - begin
        if device.type == 'cuda':
            result.update(allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                          reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20)
        write_json(a.out, result)
        print(json.dumps(result, indent=2))
        return
    del front
    lm = speech_lm('face-pilot', device)
    cfg = C.FACE_PILOT['tower']
    result.update(lm_architecture=[len(lm.transformer.layers),lm.dim], lm_release=lm.vera_release,
                  frozen=not any(p.requires_grad for p in lm.parameters()),
                  max_relative_l2=a.max_relative_l2,role_orders=[])
    for ai, bi in ((0,1),(1,0)):
        user, agent = rows[ai], rows[bi]
        st = S.build_streams(agent['audio'][:, :frames], user['audio'][:, :frames], agent['text'][:frames],
                             agent['voice'], prompt, C.SpeechConfig())
        valid = torch.as_tensor(st.tokens[None], device=device)
        fast = S.teacher_forced_fast(lm, valid, cfg.speech_layers).float()
        inc = S.streaming_states(lm, st, layers=cfg.speech_layers)
        fast, inc = fast[:, st.prompt_frames:], inc[:, st.prompt_frames:]
        diff = fast - inc
        rel_l2 = float(diff.norm() / inc.norm().clamp_min(1e-8))
        interior = inc[:, 1:-1]
        shifted_errors = {str(offset): float((fast[:, 1 + offset:frames - 1 + offset] - interior).norm()
                                             / interior.norm().clamp_min(1e-8)) for offset in (-1, 0, 1)}
        control = user['audio'][:, :frames].astype(np.int64)
        output = S.sampled_tokens(lm, control, frames, seed=0, tap=False)
        with_tap = S.sampled_tokens(lm, control, frames, seed=0, tap=True)
        result['role_orders'].append({'partner':a.participant[ai],'agent':a.participant[bi],
                                      'prompt_frames':st.prompt_frames,'state_offset':0,'relative_l2_error':rel_l2,
                                      'relative_l2_by_diagnostic_offset':shifted_errors,
                                      'maximum_abs_state_diff':float(diff.abs().max()),
                                      'decoded_token_output_count':len(output), 'sampled_tokens_unchanged_by_taps':bool(np.array_equal(output,with_tap))})
    if device.type == 'cuda':
        result.update(allocated_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                      reserved_peak_mib=torch.cuda.max_memory_reserved()/2**20)
    result['elapsed_s'] = time.perf_counter()-begin
    write_json(a.out,result)
    print(json.dumps(result,indent=2))
    good = all(x['sampled_tokens_unchanged_by_taps'] and x['decoded_token_output_count'] > 0
               and x['relative_l2_error'] <= a.max_relative_l2
               and min(x['relative_l2_by_diagnostic_offset'], key=x['relative_l2_by_diagnostic_offset'].get) == '0'
               for x in result['role_orders'])
    if not result['frozen'] or not good:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
