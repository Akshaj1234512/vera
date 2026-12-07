"""Run DyaPlex's PCM-to-PCM integration with small random upstream speech modules and the saved face codec."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch
import wave

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex import config as C, speech as S
from dyaplex.codec_train import load_codecs
from dyaplex.live_face import PersonaPlexFaceSession, RecordedPartnerFace, collect_replay, save_replay
from dyaplex.pcm_speech import tiny_mimi
from dyaplex.prepare import load_norm
from dyaplex.tower import MotionTower
from moshi.models import loaders
from speech_ai.face_clock import FaceSink


def verify_offsets(sessions, tone, out):
    playback = {}
    runs = []
    for offset, session in sessions.items():
        with session:
            with S.LayerTap(session.lm, keep_dtype=True, layers=session.model.cfg.speech_layers, last_only=True) as tail:
                session.reset()
            previous = tail.last()
            received = []
            append = session.motion.append_speech

            def capture(value):
                received.append(value.clone())
                return append(value)

            blocks, mapped = [], []
            with patch.object(session.motion, 'append_speech', side_effect=capture):
                for tick in range(16):
                    with S.LayerTap(session.lm, keep_dtype=True, layers=session.model.cfg.speech_layers) as current:
                        now = (tick + 1) / loaders.FRAME_RATE
                        pcm = tone[tick * 137:tick * 137 + session.hop]
                        step = session.push(pcm, now, now)
                    state = current.last()
                    torch.testing.assert_close(received[-1], previous if offset == -1 else state, rtol=0, atol=0)
                    mapped.append(step['speech_source_motion_frame'])
                    previous = state
                    if step['pcm'] is not None:
                        blocks.append(step['pcm'])
            if mapped != list(range(offset, 16 + offset)) or not blocks:
                raise ValueError('Live trace has inconsistent speech frame indices or lacks output audio')
            playback[offset] = np.concatenate(blocks)
            runs.append({'offset': offset, 'source_motion_frames': mapped, 'exactly_verified_states': len(received),
                         'output_samples': len(playback[offset])})
    np.testing.assert_array_equal(playback[0], playback[-1])
    (out / 'offsets.json').write_text(json.dumps({'fixture': 'random upstream speech modules and fixture tower',
                                               'samples_identical_between_offsets': len(playback[0]),
                                               'runs': runs}, indent=2) + '\n')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--codec', type=Path, required=True)
    p.add_argument('--tower', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--partner', type=Path)
    p.add_argument('--partner-tokens', type=Path)
    p.add_argument('--partner-fid')
    p.add_argument('--interruption-replay', action='store_true', help='Save a paced interruption exercise with observed partner input')
    p.add_argument('--portaudio', action='store_true', help='Run the native speech and face path with the private PulseAudio devices')
    p.add_argument('--portaudio-seconds', type=float, default=6.4)
    p.add_argument('--audit-offsets', action='store_true', help='Check both state offsets against native layer taps')
    a = p.parse_args()
    if any((a.partner, a.partner_fid, a.partner_tokens)) and not all((a.partner, a.partner_fid, a.partner_tokens)):
        p.error('The observed partner exercise requires its WAV, token manifest and participant ID')
    if a.interruption_replay and not a.partner:
        p.error('The interruption exercise requires the recorded partner')
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    sr, hz = loaders.SAMPLE_RATE, loaders.FRAME_RATE
    mimi = tiny_mimi()
    voice = a.out / 'synthetic-prompt.wav'
    tone = np.sin(2 * np.pi * 220 * np.arange(sr) / sr) * 0.1
    with wave.open(str(voice), 'wb') as fd:
        fd.setparams((1, 2, sr, 0, 'NONE', ''))
        fd.writeframes((32767 * tone).astype('<i2').tobytes())
    ck = torch.load(a.tower, map_location='cpu', weights_only=False)
    speech_cfg = C.SpeechConfig(**ck.get('signature', {}).get('speech', {}))
    model = MotionTower(C.TowerConfig(**ck['tower'])).eval()
    model.load_state_dict(ck['model'])
    lm = S.build_lm(replace(C.TINY['speech'], num_layers=max(model.cfg.speech_layers) + 1)).requires_grad_(False)
    codec = load_codecs(a.codec, 'cpu', ('face',))['face']
    rows = []
    delayed = {'partner_codes': np.full(4, C.PART_BAND['face'], dtype=np.int64), 'partner_source_s': .08,
               'partner_arrival_s': .11}
    early = {**delayed, 'partner_arrival_s': .08}
    norm = load_norm(a.prepared)['face']
    if a.audit_offsets:
        sessions = {offset: PersonaPlexFaceSession(model, mimi, lm, codec, norm, voice, [5, 6],
                                                   speech_cfg=replace(speech_cfg, state_offset=offset))
                    for offset in C.CAUSAL_STATE_OFFSETS}
        verify_offsets(sessions, tone, a.out)
        return
    session = PersonaPlexFaceSession(model, mimi, lm, codec, norm, voice, [5, 6], speech_cfg=speech_cfg)
    if a.portaudio:
        from dyaplex.device_face import run_device

        run_device(session, a.out, FaceSink(), 'full',
                   {'fixture': 'random speech modules and motion tower, transferred face codec',
                    'speech_state_offset': speech_cfg.state_offset},
                   device=('pulse', 'pulse'), seconds=a.portaudio_seconds, cancellations={18, 19, 49}, resumes={23, 49},
                   hold_blocks=4, latency=.18)
        return
    with session:
        for i in range(13):
            sec = (i + 1) / hz
            block = tone[:session.hop] if i < 6 else np.zeros(session.hop, dtype=np.float32)
            # An early cue followed by the same cue on the next tick would still
            # pass the age limit. A delayed, new cue is usable once it arrives.
            kwargs = early if i < 2 else {**delayed, 'partner_source_s': .24, 'partner_arrival_s': .31}
            result = session.push(block, sec, sec, **kwargs)
            rows.append({'tick': i, 'presented_motion_tick': result['presented_motion_frame'],
                         'partner_face': result['partner_face_valid'], 'pcm_samples': len(result['pcm']) if result['pcm'] is not None else 0,
                         'q_finite': bool(np.isfinite(result['face_q']).all()), 'compute_ms': result['compute_s'] * 1000})
        delay = session.gen.max_delay
        session.reset()
        reset = session.push(tone[:session.hop], 1 / hz, 1 / hz, **early)
        assert reset['partner_face_valid']
        captured = []
        if a.partner:
            from moshi.models.lm import load_audio

            session.reset()
            start_tick = 250  # 20 s, the frozen S0062 window boundary
            observed = RecordedPartnerFace(a.prepared, a.codec, a.partner_tokens, a.partner_fid,
                                           a.partner, start_tick, delay_ticks=1)
            audio = load_audio(str(a.partner), sr)[0]
            audio = audio[start_tick * session.hop:]
            for i in range(10):
                sec = (i + 1) / hz
                cue = observed.cue(i, 10)
                result = session.push(audio[i * session.hop:(i + 1) * session.hop], sec, sec, **cue)
                assert result['partner_face_valid'] == bool(cue)
                captured.append({'tick': i, 'partner_face_valid': result['partner_face_valid'],
                                 'source_s': cue.get('partner_source_s'), 'arrival_s': cue.get('partner_arrival_s'),
                                 'presented_motion_tick': result['presented_motion_frame']})
            assert not captured[0]['partner_face_valid'] and any(x['partner_face_valid'] for x in captured[1:])
            if a.interruption_replay:
                session.reset()
                n = 50
                source = {'fixture': 'random frozen speech modules, fixture tower and transferred face codec',
                          'partner_face': observed.source, 'source_clip_start_s': start_tick / hz, 'paced': True}
                baseline = collect_replay(session, audio, n, observations=observed)
                session.reset()
                interrupt = collect_replay(session, audio, n, observations=observed, paced=True,
                                           cancellations={14, 15, 34}, resumes={19, 34})
                assert all(x['motion_codes'] == y['motion_codes'] and x['partner_face_valid'] == y['partner_face_valid']
                           for x, y in zip(baseline[0], interrupt[0]))
                uncancelled = {block.tick: block for block in baseline[1]}
                for block in interrupt[1]:
                    np.testing.assert_array_equal(block.pcm, uncancelled[block.tick].pcm)
                    np.testing.assert_array_equal(block.q, uncancelled[block.tick].q)
                expected = set(range(14)) | set(range(19, 34)) | set(range(34, n))
                for item in interrupt[0]:
                    f = item['tick'] - session.gen.max_delay
                    stale_at_cancel = any(f < start <= item['tick'] for start in (14, 15, 34))
                    allowed = f >= 0 and f in expected and not stale_at_cancel
                    assert item['presented_motion_frame'] == (f if allowed else None)
                save_replay(a.out, 'full', FaceSink(), audio, n, session, interrupt, source)
    assert delay > 0 and reset['pcm'] is None and reset['presented_motion_frame'] is None
    assert [row['presented_motion_tick'] for row in rows] == [None] * delay + list(range(len(rows) - delay))
    assert all(row['q_finite'] for row in rows)
    assert all(row['pcm_samples'] == sr / hz for row in rows[delay:])
    assert [row['tick'] for row in rows if row['partner_face']] == [0, 3]
    report = {'fixture': 'random upstream Mimi and PersonaPlex, transferred face codec and fixture motion tower',
              'speech_delay_ticks': delay, 'audio_rate': sr, 'tick_hz': hz, 'frames': rows, 'reset_ok': True}
    if captured:
        report['recorded_observations'] = {'source': observed.source, 'input_start_s': start_tick / hz, 'frames': captured}
    (a.out / 'integration.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
