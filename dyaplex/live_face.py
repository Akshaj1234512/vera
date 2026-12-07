"""Incremental PersonaPlex and face-v1 motion. Input and output blocks use 24 kHz PCM."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import time
import wave

import numpy as np
import torch

from speech_ai.artifacts import file_digest
from speech_ai.embodiment import CHANNELS, UNITS, eye_axes
from speech_ai.face_clock import FaceSink, FaceTarget
from speech_ai.gaze import DirectionTrack, GazeController
from speech_ai.human import retarget
from speech_ai.playback import PCM_ARTICULATION, ROBOT_RMS_GATE, robot_audio_rms
from . import config as C
from .codec import FaceCodecDecoder
from .face_data import FAU
from .generate import Session
from .layout import FACE, in_band
from .partner_face import LivePartnerFace, MAX_AGE_S
from .prepare import load_meta, load_norm, load_valid
from .rig import face_human_channels
from .speech import LayerTap, enable_streaming_taps
from .tower import MotionTower


class RecordedPartnerFace:
    """Replay verified encoded observations on an incoming 12.5 Hz media clock."""

    def __init__(self, prepared, codecs, tokens, fid, audio, start_tick, delay_ticks):
        meta = load_meta(prepared, fid)
        provenance = json.loads((tokens / 'tokens.json').read_text())
        wav_sha = file_digest(audio)
        if (meta['stats']['face_source'] != FAU or meta.get('wav_sha256') != wav_sha
                or provenance['layout'] != 'face-v1' or provenance['source'] != FAU
                or provenance['codec_sha256'] != file_digest(codecs / 'face.pt')
                or provenance['norm_sha256'] != file_digest(prepared / 'norm.npz')):
            raise ValueError('Recorded partner audio, face codec and normalization must match the token manifest')
        code_path = tokens / f'{fid}.npy'
        entry = provenance['participants'][fid]
        if file_digest(code_path) != entry['sha256']:
            raise ValueError('Recorded partner code file does not match the token manifest')
        self.codes = np.load(code_path, mmap_mode='r', allow_pickle=False)
        valid = load_valid(prepared, fid)['face']
        self.valid = valid[:len(valid) // 2 * 2].reshape(-1, 2).all(1)
        if (self.codes.shape != (entry['frames'], FACE.codes) or len(self.valid) != len(self.codes)
                or not np.issubdtype(self.codes.dtype, np.integer) or not in_band(self.codes, FACE)):
            raise ValueError('Recorded partner face token validity, shape or band differs from face-v1')
        self.start_tick, self.delay_ticks = start_tick, delay_ticks
        self.source = {'mode': 'recorded_observed_partner_face', 'participant': fid,
                       'audio_sha256': wav_sha, 'tokens_sha256': entry['sha256'],
                       'validity_sha256': file_digest(prepared / 'valid' / f'{fid}.npz'),
                       'delay_ticks': delay_ticks}

    def cue(self, tick, input_ticks):
        relative = tick - self.delay_ticks
        absolute = relative + self.start_tick
        if 0 <= relative < input_ticks and 0 <= absolute < len(self.codes) and self.valid[absolute]:
            return {'partner_codes': self.codes[absolute], 'partner_source_s': (relative + 1) / C.TOKEN_HZ,
                    'partner_arrival_s': (tick + 1) / C.TOKEN_HZ}
        return {}


class PersonaPlexFaceSession:
    """One session with frozen real speech, autoregressive motion and admitted partner codes.

    Each push receives one completed capture block. The returned PCM is the model's
    generated robot speech. A playback adapter chooses its presentation timestamp.
    A missing partner face is represented by masked slots for the agent-only rollout.
    """

    def __init__(self, model, mimi, lm, codec, norm, voice, prompt_tokens, seed=0, *, speech_cfg=None):
        from moshi.models.lm import LMGen

        self.model, self.mimi, self.lm, self.codec, self.norm = model, mimi, lm, codec, norm
        self.speech_cfg = speech_cfg if speech_cfg is not None else C.SpeechConfig()
        if self.speech_cfg.state_offset not in C.CAUSAL_STATE_OFFSETS:
            raise ValueError('Live motion requires a causal speech offset of -1 or 0')
        self.device = next(lm.parameters()).device
        self.rate = int(mimi.sample_rate)
        self.hop = round(self.rate / C.TOKEN_HZ)
        self.seed = seed
        self.gen = LMGen(lm, device=self.device, sample_rate=self.rate, frame_rate=mimi.frame_rate,
                         audio_silence_frame_cnt=self.speech_cfg.silence_frames)
        self.gen.load_voice_prompt(str(voice))
        self.gen.text_prompt_tokens = prompt_tokens
        self.face_decoder = FaceCodecDecoder(codec)
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self.stack.enter_context(self.mimi.streaming(1))
            self.stack.enter_context(self.gen.streaming(1))
            enable_streaming_taps(self.gen)
            self.reset()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()

    @torch.no_grad()
    def reset(self):
        torch.manual_seed(self.seed)
        self.mimi.reset_streaming()
        self.gen.reset_streaming()
        self.previous_speech = None
        if self.speech_cfg.state_offset == -1:
            # The first conversation frame follows the last prompt state in a -1 run.
            with LayerTap(self.lm, keep_dtype=True, layers=self.model.cfg.speech_layers, last_only=True) as tap:
                self.gen.step_system_prompts(self.mimi)
            self.previous_speech = tap.last()
        else:
            self.gen.step_system_prompts(self.mimi)
        self.mimi.reset_streaming()
        self.motion = Session(self.model, [], C.SampleConfig(), self.seed)
        self.face_decoder.reset()
        self.awaiting_audio = deque(maxlen=self.gen.max_delay + 1)
        self.time_s = None
        self.partner_source_s = -1.0
        self.playback_epoch = 0
        self.playback_enabled = True

    @torch.no_grad()
    def push(self, pcm, capture_s, arrival_s, partner_codes=None, partner_source_s=None, partner_arrival_s=None, *,
             cancel=False, resume=False):
        pcm = np.asarray(pcm, dtype=np.float32)
        if (pcm.shape != (self.hop,) or not np.isfinite(pcm).all() or not np.isfinite([capture_s, arrival_s]).all()
                or not 0 <= capture_s <= arrival_s or self.time_s is not None and capture_s <= self.time_s):
            raise ValueError('Expected one monotonic, finite, completed partner PCM block')
        self.time_s = capture_s
        if cancel:
            self.playback_epoch += 1
            self.playback_enabled = False
        if resume:
            self.playback_enabled = True
        mark = time.perf_counter()
        admitted = (partner_codes is not None and partner_source_s is not None and partner_arrival_s is not None
                    and max(0, capture_s - MAX_AGE_S) <= partner_source_s <= capture_s
                    and partner_source_s > self.partner_source_s
                    and partner_source_s <= partner_arrival_s <= arrival_s)
        inp = self.mimi.encode(torch.as_tensor(pcm[None, None], device=self.device))[:, :8]
        # A one-call tap leaves the untouched generated speech output on the upstream path.
        with LayerTap(self.lm, keep_dtype=True, layers=self.model.cfg.speech_layers) as tap:
            output = self.gen.step(inp)
        speech = tap.last()
        if self.speech_cfg.state_offset == -1:
            speech, self.previous_speech = self.previous_speech, speech
        pcm_out = None if output is None else self.mimi.decode(output[:, 1:9])[0, 0].float().cpu().numpy()
        if pcm_out is not None and (pcm_out.shape != (self.hop,) or not np.isfinite(pcm_out).all()):
            raise RuntimeError('Mimi produced an invalid presentation block')
        self.motion.append_speech(speech)
        current_frame = self.motion.frame
        _, own_codes = self.motion.step_frame(partner_codes if admitted else None, partner_missing=not admitted)
        if admitted:
            self.partner_source_s = partner_source_s
        decode_start = time.perf_counter()
        local_codes = torch.as_tensor(own_codes[None, None] - C.PART_BAND['face'], device=next(self.codec.parameters()).device)
        decoded = self.face_decoder.push(local_codes)[0].cpu().numpy()
        face_decode_s = time.perf_counter() - decode_start
        human, _ = face_human_channels(decoded, self.norm, FAU)
        allowed_epoch = self.playback_epoch if self.playback_enabled else None
        self.awaiting_audio.append((current_frame, allowed_epoch, retarget(human), own_codes))
        # LMGen.step releases the undelayed audio for current_frame - max_delay.
        # Decode prompt-tail tokens for Mimi state, but present only conversation frames.
        present_frame, present_q, present_codes = None, np.zeros((2, len(CHANNELS))), None
        blocked_frame = None
        if len(self.awaiting_audio) > self.gen.max_delay:
            delayed_frame, delayed_epoch, delayed_q, delayed_codes = self.awaiting_audio.popleft()
            if pcm_out is None or delayed_frame != current_frame - self.gen.max_delay:
                raise RuntimeError('Speech and motion token clocks diverged')
            if self.playback_enabled and delayed_epoch == self.playback_epoch:
                present_frame, present_q, present_codes = delayed_frame, delayed_q, delayed_codes
            else:
                blocked_frame = delayed_frame
        return {'pcm': pcm_out if present_frame is not None else None, 'face_q': present_q,
                'codes': own_codes, 'capture_s': capture_s, 'blocked_motion_frame': blocked_frame,
                'decoded_audio': present_frame is not None or blocked_frame is not None,
                'playback_epoch': self.playback_epoch, 'playback_enabled': self.playback_enabled,
                'speech_source_motion_frame': current_frame + self.speech_cfg.state_offset,
                'generated_motion_frame': current_frame, 'presented_motion_frame': present_frame,
                'presented_motion_codes': present_codes,
                'arrival_s': arrival_s, 'partner_face_valid': admitted, 'face_decode_s': face_decode_s,
                'compute_s': time.perf_counter() - mark}


@dataclass(frozen=True)
class Presentation:
    tick: int
    epoch: int
    start_s: float
    ready_s: float
    pcm: np.ndarray
    q: np.ndarray


def render_presentation(blocks, cutoffs, sink, rate, hop, end_s, gaze=None):
    """Resolve the replay playback timeline and emit commands on its causal 20 Hz clock."""
    output = np.zeros(int(np.ceil(end_s * rate)), np.float32)
    kept = deque()
    intervals = {}
    for block in blocks:
        start = round(block.start_s * rate)
        stop = min(start + hop, len(output))
        if block.epoch in cutoffs:
            stop = min(stop, int(np.ceil(cutoffs[block.epoch] * rate)))
        if stop > start:
            output[start:stop] = block.pcm[:stop - start]
            kept.append((start / rate, stop / rate, block))
            intervals[block.tick] = (start / rate, stop / rate)
    ticks = np.arange(int(np.ceil(end_s * 20))) / 20
    commands, gaze_active, admitted, robot_voice = [], [], [], []
    cancellations = deque(sorted(cutoffs.values()))
    for sec in ticks:
        while cancellations and cancellations[0] <= sec + 1e-9:
            cancellations.popleft()
            sink.invalidate()
        while kept and kept[0][1] <= sec + 1e-9:
            kept.popleft()
        target, tick, active = None, -1, False
        if kept and kept[0][0] <= sec + 1e-9:
            start, _, block = kept[0]
            subframe = int(sec + 1e-9 >= start + 1 / C.MOTION_FPS)
            target = FaceTarget(start + subframe / C.MOTION_FPS, block.ready_s, block.q[subframe])
            active = robot_audio_rms(block.pcm.reshape(2, -1)[subframe]) > ROBOT_RMS_GATE
            tick = block.tick
        else:
            sink.invalidate()
        commands.append(sink.step(sec, target, max_step_s=0.05, direction=gaze.arrived(sec) if gaze else None,
                                  articulation_active=active)[0])
        gaze_active.append(sink.gaze.active if gaze else False)
        admitted.append(tick)
        robot_voice.append(active)
    return output, ticks, np.asarray(commands), gaze_active, admitted, intervals, robot_voice


def collect_replay(engine, audio, n, *, observations=None, paced=False, cancellations=(), resumes=()):
    """Admit file blocks incrementally. Presentation timestamps are scheduled replay surrogates."""
    if not n or any(tick < 0 or tick >= n for tick in set(cancellations) | set(resumes)):
        raise ValueError('Cancellation and resume times must fall within the recorded input')
    dt = 1 / C.TOKEN_HZ
    start_wall = time.perf_counter()
    events, planned, cutoffs = [], [], {}
    next_play = 0.0
    for tick in range(n + engine.gen.max_delay):
        capture = (tick + 1) * dt
        if paced:
            time.sleep(max(0, start_wall + capture - time.perf_counter()))
        # Drain completed recorded frames through the model's fixed audio token delay.
        block = audio[tick * engine.hop:(tick + 1) * engine.hop] if tick < n else np.zeros(engine.hop, np.float32)
        cue = observations.cue(tick, n) if observations is not None and tick < n else {}
        arrival = max(capture, time.perf_counter() - start_wall) if paced else capture
        cancel, resume = tick in cancellations, tick in resumes
        if cancel:
            cutoffs[engine.playback_epoch] = arrival
            next_play = arrival
        step = engine.push(block, capture, arrival, **cue, cancel=cancel, resume=resume)
        ready = max(arrival, time.perf_counter() - start_wall) if paced else arrival
        present = None
        if step['pcm'] is not None:
            # Round up so quantization to a playback sample cannot precede readiness.
            present = np.ceil(max(ready, next_play) * engine.rate - 1e-9) / engine.rate
            planned.append(Presentation(tick, step['playback_epoch'], present, ready, step['pcm'], step['face_q']))
            next_play = present + dt
        events.append({'tick': tick, 'capture_s': capture, 'arrival_s': arrival, 'scheduled_presentation_s': present,
                       'ready_s': ready, 'decoded_audio': step['decoded_audio'], 'generated_audio': step['pcm'] is not None,
                       'motion_codes': step['codes'].tolist(), 'generated_motion_frame': step['generated_motion_frame'],
                       'speech_source_motion_frame': step['speech_source_motion_frame'],
                       'presented_motion_frame': step['presented_motion_frame'],
                       'blocked_motion_frame': step['blocked_motion_frame'], 'playback_epoch': step['playback_epoch'],
                       'playback_enabled': step['playback_enabled'], 'cancel': cancel, 'resume': resume,
                       'eof_flush': tick >= n, 'compute_s': step['compute_s'], 'face_decode_s': step['face_decode_s'],
                       'partner_face_valid': step['partner_face_valid'], 'partner_face_source_s': cue.get('partner_source_s'),
                       'partner_face_arrival_s': cue.get('partner_arrival_s')})
    return events, planned, cutoffs, max(events[-1]['ready_s'] + dt, next_play)


def save_replay(out, profile, sink, audio, n, engine, replay, source, gaze=None):
    events, planned, cutoffs, end = replay
    output, timestamps, commands, gaze_active, admitted, intervals, robot_voice = render_presentation(
        planned, cutoffs, sink, engine.rate, engine.hop, end, gaze)
    for event in events:
        event['presentation_s'], event['presentation_end_s'] = intervals.get(event['tick'], (None, None))
    partner = np.pad(audio[:n * engine.hop], (0, len(output) - n * engine.hop))
    with wave.open(str(out / 'duplex.wav'), 'wb') as f:
        f.setparams((2, 2, engine.rate, 0, 'NONE', ''))
        f.writeframes((np.clip(np.column_stack((output, partner)), -1, 1) * 32767).astype('<i2').tobytes())
    np.savez_compressed(out / 'control.npz', time_s=timestamps, commanded_q=commands,
                        channels=CHANNELS, units=[UNITS[j] for j in CHANNELS], gaze_active=gaze_active,
                        playback_block_tick=admitted, playback_own_active=robot_voice)
    save_simulation(out, profile, timestamps, commands, gaze is not None)
    (out / 'events.json').write_text(json.dumps({**source, 'mode': 'incremental_file_input',
                                               'playback_clock': 'scheduled replay surrogate',
                                               'articulation_gate': PCM_ARTICULATION, 'robot_rms_gate': ROBOT_RMS_GATE,
                                               'face_decoder': engine.face_decoder.implementation,
                                               'epoch_cutoff_s': cutoffs, 'events': events}, indent=2) + '\n')


def save_simulation(out, profile, timestamps, commands, measure_gaze):
    from speech_ai.simulate import MujocoRobot
    from speech_ai.gr_model import capability

    robot = MujocoRobot(capability(profile))
    realized, axes = [], []
    try:
        for q in commands:
            robot.command(q)
            robot.advance(0.05)
            realized.append(robot.state()[0])
            if measure_gaze:
                robot.mujoco.mj_kinematics(robot.model, robot.data)
                axes.append(eye_axes(robot.model, robot.data))
    finally:
        robot.close()
    np.savez_compressed(out / 'simulation.npz', time_s=timestamps + 0.05, realized_q=realized,
                        channels=CHANNELS, units=[UNITS[j] for j in CHANNELS], **({'eye_axis': axes} if measure_gaze else {}))


def run(args):
    import sentencepiece
    from moshi.models import loaders
    from moshi.offline import wrap_with_system_tags
    from .codec_train import load_codecs
    from .pcm_resample import CAUSAL_RESAMPLER, load_causal_audio
    from .streams import prompt as stream_prompt
    from .train_tower import speech_lm
    from .vendor import PERSONAPLEX_CHECKPOINT, personaplex_tokenizer_files, verify

    verify()
    device = torch.device(args.device)
    if device.type == 'cuda' and torch.cuda.device_count() != 1:
        raise ValueError('Exactly one CUDA device must be visible')
    ck = torch.load(args.tower, map_location='cpu', weights_only=False)
    sig = ck['signature']
    if sig['config'] != 'face-pilot' or ck['tower']['motion_layout'] != 'face-v1':
        raise ValueError('Live use requires a trained real face-v1 pilot')
    scfg = C.SpeechConfig(**sig['speech'])
    if scfg.state_offset not in C.CAUSAL_STATE_OFFSETS:
        raise ValueError('The checkpoint requires a future speech state')
    if (file_digest(args.codecs / 'face.pt') != sig['artifacts']['codec']
            or file_digest(args.prepared / 'norm.npz') != sig['artifacts']['norm']):
        raise ValueError('Codec or normalization does not match the motion checkpoint')
    if not args.voice.is_file():
        raise ValueError('Provide an approved local WAV voice prompt')
    voice_sha = file_digest(args.voice)
    training_voice_sha = None
    prompt_path = args.prepared / 'streams' / 'prompt.json'
    if prompt_path.is_file() and file_digest(prompt_path) == sig['artifacts'].get('prompt'):
        training_voice_sha = stream_prompt(args.prepared).get('voice_prompt', {}).get('wav_sha256')
    start_tick = round(args.start_s * C.TOKEN_HZ)
    observations = (RecordedPartnerFace(args.prepared, args.codecs, args.partner_tokens, args.partner_fid,
                                        args.partner, start_tick, args.partner_face_delay_ticks)
                    if args.partner_tokens is not None else None)
    args.out.mkdir(parents=True, exist_ok=False)
    model = MotionTower(C.TowerConfig(**ck['tower']))
    if ck['ablation'] != 'none':
        model.ablate(ck['ablation'])
    model.load_state_dict(ck['model'])
    model.to(device).eval()
    lm = speech_lm('face-pilot', device)
    _, rev = PERSONAPLEX_CHECKPOINT
    tokenizers = personaplex_tokenizer_files(args.tokenizer_dir)
    mimi = loaders.get_mimi(tokenizers[loaders.MIMI_NAME], device)
    mimi.eval().requires_grad_(False)
    spm = sentencepiece.SentencePieceProcessor(model_file=str(tokenizers[loaders.TEXT_TOKENIZER_NAME]))
    prompt = spm.encode(wrap_with_system_tags(args.prompt))
    codec = load_codecs(args.codecs, 'cpu', ('face',))['face']
    norm = load_norm(args.prepared)['face']
    gaze = DirectionTrack(args.gaze_cues) if args.gaze_cues is not None else None
    sink = FaceSink(args.profile, gaze=GazeController() if gaze else None)
    engine = PersonaPlexFaceSession(model, mimi, lm, codec, norm, args.voice, prompt,
                                    args.seed, speech_cfg=scfg)
    source = {'speech_revision': rev, 'speech_state_offset': scfg.state_offset,
              'speech_release': lm.vera_release,
              'training_speech_context_frames': sig.get('context'), 'native_speech_context_frames': int(lm.context),
              'prompt_token_count': len(prompt), 'voice_prompt_sha256': voice_sha,
              'matches_training_voice': None if training_voice_sha is None else voice_sha == training_voice_sha}
    if args.input_device is not None:
        from .device_face import run_device

        ingress = LivePartnerFace(args.partner_face_socket, codec, norm) if args.partner_face_socket else nullcontext()
        with ingress as partner_face:
            run_device(engine, args.out, sink, args.profile, source,
                       device=tuple(int(s) if s.isdecimal() else s for s in (args.input_device, args.output_device)),
                       seconds=args.seconds, cancellations=args.cancel, resumes=args.resume, gaze=gaze,
                       hold_blocks=args.device_hold_blocks, latency=args.device_latency, partner_face=partner_face)
        return
    with engine:
        audio = load_causal_audio(args.partner, engine.rate)[0]
        audio = audio[start_tick * engine.hop:]
        n = min(len(audio) // engine.hop, int(args.seconds * C.TOKEN_HZ))
        if not n:
            raise ValueError('Partner replay needs at least 80 ms of audio')
        replay = collect_replay(engine, audio, n, observations=observations, paced=args.paced,
                                cancellations=args.cancel, resumes=args.resume)
        source = {**source, 'source_clip_start_s': args.start_s, 'paced': args.paced, 'audio_resampler': CAUSAL_RESAMPLER,
                  'gaze_source': gaze.source if gaze else None,
                  'partner_face': observations.source if observations else {'mode': 'absent'}}
        save_replay(args.out, args.profile, sink, audio, n, engine, replay, source, gaze)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('partner', type=Path, nargs='?')
    for name in ('tower', 'prepared', 'codecs', 'voice', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--input-device', help='PortAudio microphone device, paired with --output-device')
    p.add_argument('--output-device', help='PortAudio robot playback device')
    p.add_argument('--partner-face-socket', type=Path, help='Local Unix datagram socket for timestamped tracker features')
    p.add_argument('--device-hold-blocks', type=int, default=4)
    p.add_argument('--device-latency', type=float, default=.18)
    p.add_argument('--seconds', type=float, default=8)
    p.add_argument('--start-s', type=float, default=0, help='Start audio and observation replay on an 80 ms boundary')
    p.add_argument('--partner-fid', help='Participant ID of the verified input WAV and face tokens')
    p.add_argument('--partner-tokens', type=Path, help='Face-v1 token directory and manifest for observed partner replay')
    p.add_argument('--partner-face-delay-ticks', type=int, choices=(0, 1), default=0,
                   help='Deliver observed face at its codec tick boundary or one tick later')
    p.add_argument('--cancel', type=float, action='append', default=[], metavar='SECONDS',
                   help='Cancel playback at this block completion on the session clock')
    p.add_argument('--resume', type=float, action='append', default=[], metavar='SECONDS',
                   help='Release playback for newly generated blocks at this block completion')
    p.add_argument('--profile', default='full')
    p.add_argument('--gaze-cues', type=Path, help='Optional directions on the Samhita base-frame session clock')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--prompt', default=C.SpeechConfig().text_prompt)
    p.add_argument('--tokenizer-dir', type=Path, help='local copy of the two hash-verified PersonaPlex tokenizers')
    p.add_argument('--paced', action='store_true')
    a = p.parse_args()
    grid = a.start_s * C.TOKEN_HZ
    if not np.isfinite([grid, a.seconds]).all() or grid < 0 or abs(grid - round(grid)) > 1e-7 or a.seconds <= 0:
        p.error('Start must be a nonnegative multiple of 80 ms and duration must be positive')
    if bool(a.partner_tokens) != bool(a.partner_fid) or a.partner_face_delay_ticks and not a.partner_tokens:
        p.error('Observed partner replay requires both --partner-fid and --partner-tokens')
    if a.input_device is not None or a.output_device is not None:
        if (a.partner is not None or a.input_device is None or a.output_device is None or a.paced
                or a.partner_tokens is not None or a.start_s != 0):
            p.error('Select both PortAudio devices, with no recorded file or seek/replay options')
    elif a.partner is None:
        p.error('Provide a partner WAV or a PortAudio device pair')
    elif a.partner_face_socket is not None:
        p.error('Live partner face input requires a PortAudio device pair')
    for name in ('cancel', 'resume'):
        times = np.asarray(getattr(a, name)) * C.TOKEN_HZ
        if not np.isfinite(times).all() or np.any(times < 1) or np.any(np.abs(times - times.round()) > 1e-7):
            p.error(f'--{name} must be on a block completion at 0.08 s or later')
        setattr(a, name, set(times.round().astype(int) - 1))
    run(a)


if __name__ == '__main__':
    main()
