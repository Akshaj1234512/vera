"""Run the frozen VERA two-channel protocol and save per-role metrics and traces."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'nvidia-audio2face-audio2emotion')]
from a2f import load_audio
from duplex import replay, robot_audio_rms, ROBOT_RMS_GATE, SR, FPS, HOP, HZ, EXPERIMENTAL_RIGHT_PAD_MS
from rig import CHANNELS, UNITS, Rig, lip_aperture
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import SIM_LIMITS
from speech_ai.face_clock import FaceSink, FaceTarget
from speech_ai.gaze import DirectionTrack, GazeController
from speech_ai.playback import PCM_ARTICULATION
from dyaplex.face_data import write_json


def correlation(a, b):
    if len(a) < 3 or min(np.std(a), np.std(b)) < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def suite_window(pair):
    if pair['windows']:
        return pair['windows'][0]
    if pair['split'] == 'val':
        return {'start_s': 15, 'seconds': 12}
    raise ValueError(f"{pair['pair']}: no frozen evaluation window")


def phase_metrics(out, prepared, own, agent, user, start):
    with np.load(out / 'control.npz') as control, np.load(out / 'simulation.npz') as sim:
        q, actual, lip = control['commanded_q'], sim['realized_q'], sim['lip_aperture_m']
        # Realized sample represents the end of an actuator interval.
        t = control['time_s'] - float(control['hold_s'])
        sampled = np.clip(np.floor((t + start) * 25 + 1e-6).astype(int), 0, 10**8)
        tags = [json.loads((prepared / 'meta' / (fid + '.json')).read_text()) for fid in (agent, user)]
        own_on, partner_on = [np.logical_or.reduce([(start + t >= a) & (start + t < b) for a, b in tag['vad']], axis=0)
                              if tag['vad'] else np.zeros(len(t), bool)
                              for tag in tags]
        ref = np.load(prepared / 'parts' / 'face' / (agent + '.npy'))
        valid = np.load(prepared / 'valid' / (agent + '.npz'))['face']
        from speech_ai.human import SEAMLESS_AUS
        jaw_au = ref[np.minimum(sampled, len(ref) - 1), 6 + SEAMLESS_AUS.index('JawDrop')].astype(float)
        valid = valid[np.minimum(sampled, len(valid) - 1)] & (t >= -1e-8)
        amp = np.sqrt(np.mean(own[:len(own) // HOP * HOP].reshape(-1, HOP) ** 2, axis=1))
        env = amp[np.clip(np.floor(t * 20 + 1e-6).astype(int), 0, len(amp) - 1)]
        jaw = CHANNELS.index('jaw_open')
        neck = [CHANNELS.index(c) for c in ('neck_yaw', 'neck_pitch')]
        from dyaplex.rig import observed_head_deg
        head_deg, head_ok = observed_head_deg(prepared, agent)
        hix = np.minimum(sampled, len(head_deg) - 1)
        human_neck = np.radians(head_deg[hix][:, :2])                 # same 1:1 degree mapping as retarget()
        head_ok = head_ok[hix] & (t >= -1e-8)
        summary = {}
        for label, mask in [('speaking', own_on & ~partner_on), ('listening', partner_on & ~own_on),
                            ('overlap', own_on & partner_on), ('silence', ~own_on & ~partner_on)]:
            ok = valid & mask
            if not ok.any():
                continue
            summary[label] = {'reference_valid_frames': int(ok.sum()),
                              'commanded_jaw_deg_p95': float(np.degrees(np.percentile(q[ok, jaw], 95))),
                              'realized_jaw_deg_p95': float(np.degrees(np.percentile(actual[ok, jaw], 95))),
                              'realized_lip_aperture_mm_p95': float(1000 * np.percentile(lip[ok], 95)),
                              'jaw_tracking_mae_deg': float(np.degrees(np.mean(np.abs(actual[ok, jaw] - q[ok, jaw])))),
                              'realized_jaw_vs_fau_jaw_drop_r': correlation(actual[ok, jaw], jaw_au[ok]),
                              'loudness_vs_fau_jaw_drop_r': correlation(env[ok], jaw_au[ok]),
                              'realized_jaw_vs_audio_envelope_r': correlation(actual[ok, jaw], env[ok]),
                              'admitted_own_voice_fraction': float(np.mean(control['own_active'][ok])),
                              'realized_neck_yaw_deg_p5_p95': float(np.degrees(np.ptp(np.percentile(actual[ok, neck[0]], [5, 95])))),
                              'realized_neck_pitch_deg_p5_p95': float(np.degrees(np.ptp(np.percentile(actual[ok, neck[1]], [5, 95])))),
                              'realized_neck_speed_deg_s': float(np.degrees(np.mean(np.linalg.norm(
                                  np.diff(actual[:, neck], axis=0), axis=1)[ok[1:]]) * FPS)) if ok[1:].any() else None}
            hk = mask & head_ok
            if hk.sum() > 10:
                summary[label].update({
                    'human_neck_yaw_deg_p5_p95': float(np.degrees(np.ptp(np.percentile(human_neck[hk, 0], [5, 95])))),
                    'human_neck_pitch_deg_p5_p95': float(np.degrees(np.ptp(np.percentile(human_neck[hk, 1], [5, 95])))),
                    'neck_yaw_vs_human_r': correlation(actual[hk, neck[0]], human_neck[hk, 0]),
                    'neck_pitch_vs_human_r': correlation(actual[hk, neck[1]], human_neck[hk, 1])})
            if label in ('speaking', 'overlap'):
                scores = []
                for lag in range(-12,13):
                    ix = np.arange(max(0,-lag), min(len(ok), len(ok)-lag))
                    keep = ix[ok[ix] & ok[ix + lag]]
                    corr = correlation(jaw_au[keep], actual[keep + lag, jaw])
                    if corr is not None:
                        scores.append((corr,lag))
                if scores:
                    best_corr, lag = max(scores)
                    summary[label]['jaw_fau_peak_lag_ms'] = 1000 * lag / FPS
                    summary[label]['jaw_fau_peak_lag_r'] = best_corr
        limits = SIM_LIMITS[:, 1:].astype(np.float64)
        constraint = {'range_violations': int(((q < limits[:,0] - 1e-7) | (q > limits[:,1] + 1e-7)).sum()),
                      'velocity_violations': int((np.abs(np.diff(q, axis=0)) * FPS > limits[:,2] + 1e-7).sum()),
                      'all_finite': bool(np.isfinite(q).all() and np.isfinite(actual).all())}
    return summary, constraint


def replay_face_track(out, own, partner, targets, source_s, available_s, valid, hold, evidence, *, duplex_audio=False,
                      gaze=None, playback_gate_hz=None):
    """Project a face track onto the same 60 Hz boundary and MuJoCo replay as A2F."""
    if any(np.any(np.diff(t) < 0) for t in (source_s, available_s)):
        raise ValueError('Expected ordered source and availability clocks')
    rig, sink = Rig(), FaceSink(gaze=GazeController() if gaze else None)
    skip = round(hold * HZ) * HOP
    hold = skip / SR
    clock = np.arange(round((len(own) + skip) * FPS / SR)) / FPS
    own_blocks = own.reshape(-1, HOP)
    admitted = robot_audio_rms(own_blocks) > ROBOT_RMS_GATE
    if duplex_audio:
        own = np.where(admitted[:, None], own_blocks, 0).ravel()
        partner = np.pad(partner[:-HOP], (HOP, 0))  # completed at the next capture tick
    playback_activity = None
    if playback_gate_hz is not None:
        hop = round(SR / playback_gate_hz)
        pcm = np.pad(own, (0, -len(own) % hop)).reshape(-1, hop)
        voice = robot_audio_rms(pcm) > ROBOT_RMS_GATE
        frame = np.floor((clock - hold + 1e-9) * playback_gate_hz).astype(int)
        playback_activity = (frame >= 0) & (frame < len(voice)) & voice[np.clip(frame, 0, len(voice) - 1)]
    shown_s = source_s + hold
    commands, has_target, gaze_active = [], [], []
    latest = -1
    for step, sec in enumerate(clock):
        display_idx = np.searchsorted(shown_s, sec + 1e-9, side='right') - 1
        ready_idx = np.searchsorted(available_s, sec + 1e-9, side='right') - 1
        idx = min(display_idx, ready_idx)
        sample = None
        if idx > latest:
            latest = idx
            sample = FaceTarget(hold + source_s[idx], available_s[idx], targets[idx], bool(valid[idx]))
        command, fresh = sink.step(sec, sample, direction=gaze.arrived(sec) if gaze else None,
                                   articulation_active=playback_activity is None or playback_activity[step])
        commands.append(command)
        has_target.append(fresh)
        gaze_active.append(sink.gaze.active if gaze else False)
    commands = np.stack(commands)
    waveform = np.pad(np.stack([own, partner], axis=1), ((skip, 0), (0, 0)))
    own_active = np.repeat(np.pad(admitted, (skip // HOP, 0)), FPS // HZ)
    sim = rig.simulate(commands, FPS, measure_gaze=gaze is not None)
    out.mkdir()
    sf.write(out / 'playback.wav', waveform, SR)
    np.savez_compressed(out / 'control.npz', time_s=clock, commanded_q=commands, channels=CHANNELS,
                        units=[UNITS[j] for j in CHANNELS], hold_s=hold, own_active=own_active,
                        face_available=has_target, input_source_s=source_s, input_available_s=available_s,
                        gaze_active=gaze_active,
                        **({'playback_own_active': playback_activity} if playback_activity is not None else {}))
    np.savez_compressed(out / 'simulation.npz', time_s=clock + 1 / FPS, realized_q=sim['measured'],
                        channels=CHANNELS, landmark_names=rig.landmark_names, landmarks_m=sim['landmarks'],
                        lip_aperture_m=lip_aperture(sim['landmarks']), **({'eye_axis': sim['eye_axis']} if gaze else {}))
    report = {'input_mode': evidence['input_mode'], 'timing': 'offline_structural_availability',
              'seconds_source': len(own) / SR, 'hold_s': hold, 'speaking_frames': int(own_active.sum()),
              'speaking_face_missing': int((own_active & ~np.asarray(has_target)).sum()), 'late_over_5ms': None,
              'gaze_source': gaze.source if gaze else None,
              'articulation_gate': PCM_ARTICULATION if playback_activity is not None else None,
              'robot_rms_gate': ROBOT_RMS_GATE if playback_activity is not None else None,
              'simulation': sim['report'], 'source': evidence}
    write_json(out / 'metrics.json', report)
    return report


def articulation_baseline(out, own, partner, hold, kind, calibration=None):
    """Causal 50 ms envelope and static neutral on the duplex playback clock."""
    rms = robot_audio_rms(own.reshape(-1, HOP))
    t = np.arange(len(rms)) / HZ
    targets = np.broadcast_to(FaceSink().neutral, (len(t), len(CHANNELS))).copy()
    evidence = {'input_mode': 'duplex_recorded_audio', 'baseline': kind, 'robot_rms_gate': ROBOT_RMS_GATE}
    if kind in ('loudness', 'loudness-lips'):
        rms_full_open, amplitude_deg = 10 ** (-18 / 20), 20.0
        ratio = np.clip((rms - ROBOT_RMS_GATE) / (rms_full_open - ROBOT_RMS_GATE), 0, 1)
        jaw = CHANNELS.index('jaw_open')
        targets[:, jaw] += np.radians(amplitude_deg) * ratio
        if kind == 'loudness-lips':
            from scripts.vera_articulation_calibration import rig_fingerprint

            preset = json.loads(calibration.read_text())
            opening = np.asarray(preset['target_q'], float)
            movable = [i for i, name in enumerate(CHANNELS) if name == 'jaw_open' or name.startswith(('upper_lip_', 'lower_lip_'))]
            limits = SIM_LIMITS[:, 1:3].astype(float)
            if (preset['method'] != kind or tuple(preset['channels']) != CHANNELS or preset['rig_sha256'] != rig_fingerprint()
                    or opening.shape != (len(CHANNELS),) or not np.isfinite(opening).all()
                    or np.any(opening < limits[:, 0]) or np.any(opening > limits[:, 1])
                    or not set(np.flatnonzero(opening)).issubset(movable)
                    or not np.isclose(opening[jaw], np.radians(amplitude_deg))
                    or preset['rms_full_open_dbfs'] != -18):
                raise ValueError('Coordinated opening profile must match the current rig and jaw envelope')
            evidence['calibration_sha256'] = file_digest(calibration)
            opening[jaw] = 0
            targets += ratio[:, None] * opening
        evidence.update({'full_open_dbfs_rms': -18, 'full_open_deg': amplitude_deg})
    return replay_face_track(out, own, partner, targets, t, t + 1 / HZ, np.ones(len(t), bool), hold,
                             evidence, duplex_audio=True)


def projected_case(args, model, pair, agent, start, seconds, own, partner, out):
    from dyaplex import config as C
    from dyaplex.face_data import FAU
    from dyaplex.rig import face_human_channels
    from dyaplex.prepare import load_meta, load_valid
    from speech_ai.human import retarget

    lo, hi = round(start * C.MOTION_FPS), round((start + seconds) * C.MOTION_FPS)
    indices = np.arange(lo, hi)
    if model is not None:
        first = lo // 2
        human, codes, supported, fields, evidence = model.predict(
            pair, agent, first, (hi + 1) // 2, partner_mode=args.partner_mode,
            partner_delay_ticks=args.partner_delay_ticks, exact=True)
        human = human[lo - 2 * first:hi - 2 * first]
        valid = np.ones(len(indices), dtype=bool)
        ready_s = (indices // 2 + 1) / C.TOKEN_HZ - start
        evidence['checkpoint_sha256'] = args.checkpoint_sha256
    else:
        source = load_meta(args.prepared, agent)['stats']['face_source']
        if source != FAU:
            raise ValueError('Observed-motion reference expects the archived FAU/jaw proxy')
        raw = np.load(args.prepared / 'parts' / 'face' / f'{agent}.npy', mmap_mode='r')[lo:hi]
        stats = {'mean': np.zeros(raw.shape[1], dtype=np.float32), 'std': np.ones(raw.shape[1], dtype=np.float32)}
        human, _ = face_human_channels(raw, stats, source)
        valid = load_valid(args.prepared, agent)['face'][lo:hi]
        ready_s = (indices + 1) / C.MOTION_FPS - start
        evidence = {'input_mode': 'observed_own_fau_proxy', 'reference_motion_as_input': True}
        if args.path == 'observed-head-face':
            from dyaplex.rig import observed_gaze, observed_head_deg
            from speech_ai.human import HEAD_SCALE_DEG
            deg, body_ok = observed_head_deg(args.prepared, agent)
            gaze, _ = observed_gaze(args.prepared, agent)
            human[:, :3] = np.clip(deg[lo:hi] / HEAD_SCALE_DEG, -1, 1)
            human[:, 3:5] = gaze[lo:hi]
            valid = valid & body_ok[lo:hi]
            evidence['input_mode'] = 'observed_own_fau_proxy_smplh_head_and_gaze'

    if len(human) != len(indices) or len(valid) != len(indices):
        raise ValueError('Held-out input is shorter than its frozen window')
    report = replay_face_track(out, own, partner, retarget(human), indices / C.MOTION_FPS - start, ready_s,
                               valid, args.hold, evidence, gaze=DirectionTrack(args.gaze_cues) if args.gaze_cues else None,
                               playback_gate_hz=C.MOTION_FPS if args.dyaplex_playback_gate else None)
    if model is not None:
        np.savez_compressed(out / 'motion-codes.npz', codes=codes, partner_valid=supported,
                            destination_token_index=first + np.arange(len(codes)),
                            partner_source_token_index=fields['partner_source_token_index'])
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--audio-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--provider', default='cpu', choices=('cpu','cuda'))
    p.add_argument('--hold', type=float, default=0.95)
    p.add_argument('--split', choices=('test','val'), default='test')
    p.add_argument('--limit', type=int)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--paced', action='store_true')
    p.add_argument('--warm-start', action='store_true', help='Warm the A2F graph before starting each role clock')
    p.add_argument('--prefetch-noise', action='store_true', help='Prefetch seeded A2F noise during paced replay')
    p.add_argument('--experimental-right-pad-ms', type=int, choices=EXPERIMENTAL_RIGHT_PAD_MS, default=0,
                   help='Zero unavailable A2F right context while retaining the standard center crop')
    baselines = ('neutral', 'loudness', 'loudness-lips')
    p.add_argument('--path', choices=('a2f', 'dyaplex', 'observed-face', 'observed-head-face', *baselines),
                   default='a2f', help='observed-head-face adds the participant\'s recorded head posture and gaze to the FAU proxy')
    p.add_argument('--lip-calibration', type=Path, help='Frozen opening profile for the loudness-lips baseline')
    p.add_argument('--tower', type=Path)
    p.add_argument('--tokens', type=Path)
    p.add_argument('--codecs', type=Path)
    p.add_argument('--speech-mode', choices=('face-pilot', 'face-fixture'), default='face-pilot')
    p.add_argument('--speech-cache', type=Path, help='Use verified cached speech prefixes for DyaPlex replay')
    p.add_argument('--dyaplex-playback-gate', action='store_true', help='Apply the DyaPlex runtime articulation policy')
    p.add_argument('--partner-mode', choices=('matched', 'absent', 'delayed'), default='matched')
    p.add_argument('--partner-delay-ticks', type=int, default=0,
                   help='Positive lag in 80 ms ticks or matched validity support')
    p.add_argument('--affect-mode', choices=('off', 'raw', 'calibrated'), default='off')
    p.add_argument('--a2f-dialogue', help='Apply the same timed time:label,... animation cues to each A2F role')
    p.add_argument('--listener', choices=('none', 'pause'), default='none')
    p.add_argument('--gaze-cues', type=Path, help='Apply the same session-clock directions to each replay role')
    a = p.parse_args()
    suite = json.loads(a.suite.read_text())
    pairs = [r for r in suite['pairs'] if r['split'] == a.split][:a.limit]
    if not pairs:
        p.error('No pairs selected')
    if a.path != 'a2f' and a.paced:
        p.error('Projected face tracks run in offline replay mode')
    if a.path != 'a2f' and (a.warm_start or a.prefetch_noise):
        p.error('Warm-start and noise prefetch apply to the A2F path')
    if a.experimental_right_pad_ms and (a.path != 'a2f' or a.affect_mode != 'off'):
        p.error('Experimental right padding requires A2F with Audio2Emotion off')
    if a.prefetch_noise and not a.paced:
        p.error('Noise prefetch requires paced replay')
    if a.path != 'a2f' and a.affect_mode != 'off':
        p.error('Audio2Emotion animation requires the A2F path')
    dialogue = []
    if a.a2f_dialogue is not None:
        from emotion import DIALOGUE
        from vera import parse_dialogue

        if a.path != 'a2f':
            p.error('Dialogue animation cues require the A2F path')
        try:
            dialogue = parse_dialogue(a.a2f_dialogue)
        except ValueError:
            p.error('Use a comma-separated list of time:label dialogue cues')
        ticks = [round(t * HZ) for t, _ in dialogue if np.isfinite(t)]
        if (len(ticks) != len(dialogue) or len(set(ticks)) != len(ticks)
                or any(t < 0 or label not in DIALOGUE or abs(t * HZ - tick) > 1e-7
                       for tick, (t, label) in zip(ticks, dialogue))
                or any(dialogue and dialogue[-1][0] >= suite_window(pair)['seconds'] for pair in pairs)):
            p.error('Use unique known dialogue labels on the 50 ms clock inside every selected role window')
    if a.path != 'a2f' and a.listener != 'none':
        p.error('The pause listener requires the A2F duplex controller')
    if a.speech_cache is not None and a.path != 'dyaplex':
        p.error('The speech-state cache requires the DyaPlex path')
    if a.dyaplex_playback_gate and a.path != 'dyaplex':
        p.error('The DyaPlex playback gate requires the DyaPlex path')
    if (a.partner_delay_ticks < 0 or a.partner_mode == 'delayed' and not a.partner_delay_ticks
            or a.partner_delay_ticks and (a.path != 'dyaplex' or a.partner_mode == 'absent')):
        p.error('A positive partner delay requires the DyaPlex matched or delayed mode')
    if a.path not in ('a2f', 'dyaplex') and a.provider != 'cpu':
        p.error('The projected reference and procedural baselines run on CPU')
    if a.gaze_cues is not None and a.path in baselines:
        p.error('Procedural baselines have no gaze controller')
    if (a.path == 'loudness-lips') != (a.lip_calibration is not None):
        p.error('The loudness-lips path requires --lip-calibration')
    model = None
    if a.path == 'dyaplex':
        if not (a.tower and a.tokens and a.codecs):
            p.error('DyaPlex requires --tower, --tokens and --codecs')
        from dyaplex.infer import RecordedRollout

        a.checkpoint_sha256 = file_digest(a.tower)
        model = RecordedRollout(a.prepared, a.tokens, a.codecs, a.tower, a.speech_mode, a.provider,
                                speech_cache=a.speech_cache)
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for pair in pairs:
        for agent, user in pair['role_orders']:
            window = suite_window(pair)
            start, duration = window['start_s'], window['seconds']
            lo, hi = int(start * SR), int((start + duration) * SR)
            # Fixed +24 dB handles the quiet Seamless microphones. No per-clip normalization.
            own, partner = [np.clip(load_audio(a.audio_root / fid / 'audio-16k.wav')[lo:hi] * 10**(24/20), -1, 1)
                            for fid in (agent, user)]
            if len(own) != hi - lo or len(partner) != hi - lo:
                raise ValueError(f"{pair['pair']}: audio does not cover the frozen window")
            out = a.out / agent
            if a.path == 'a2f':
                rep = replay(own, partner, out, provider=a.provider, threads=a.threads, hold=a.hold, paced=a.paced,
                             affect_mode=a.affect_mode, listener=a.listener, dialogue=dialogue,
                             gaze=DirectionTrack(a.gaze_cues) if a.gaze_cues else None,
                             warm_start=a.warm_start, prefetch_noise=a.prefetch_noise,
                             right_pad_ms=a.experimental_right_pad_ms)
            elif a.path in baselines:
                rep = articulation_baseline(out, own, partner, a.hold, a.path, a.lip_calibration)
            else:
                rep = projected_case(a, model, pair['pair'], agent, start, duration, own, partner, out)
            phases, constraints = phase_metrics(out, a.prepared, own, agent, user, start)
            row = {'pair':pair['pair'], 'agent':agent, 'partner':user, 'start_s':start, 'gain_db':24,
                   'metrics':str(out/'metrics.json'), 'phase_metrics':phases, 'boundary':constraints,
                   **{k:rep.get(k) for k in ('speaking_frames','speaking_face_missing','late_over_5ms','neural_ms','retarget_ms','startup_s')}}
            rows.append(row)
            write_json(a.out / 'per-role.json', rows)
            print(json.dumps(row), flush=True)
    keys = sorted({k for r in rows for p in ('speaking','overlap','listening','silence') for k in r['phase_metrics'].get(p,{})})
    agg = {}
    for phase in ('speaking','overlap','listening','silence'):
        grouped = {}
        for key in keys:
            per_pair = []
            for item in pairs:
                group = [r['phase_metrics'].get(phase, {}).get(key) for r in rows if r['pair']==item['pair']]
                group = [x for x in group if x is not None]
                if group:
                    per_pair.append(float(np.mean(group)))
            if per_pair:
                grouped[key] = {'mean_by_conversation':float(np.mean(per_pair)), 'conversations':len(per_pair),
                                'per_conversation_min':min(per_pair), 'per_conversation_max':max(per_pair)}
        agg[phase] = grouped
    write_json(a.out / 'aggregate.json', {'path':a.path, 'provider':a.provider, 'paced':a.paced, 'roles':len(rows), 'phases':agg,
                                         'suite_sha256':file_digest(a.suite),
                                         'speech_mode':a.speech_mode if model is not None else None,
                                         'speech_source':model.speech_source if model is not None else None,
                                         'ablation':model.ablation if model is not None else None,
                                         'partner_mode':a.partner_mode if model is not None else None,
                                         'partner_delay_ticks':a.partner_delay_ticks if model is not None else None,
                                         'articulation_gate':PCM_ARTICULATION if a.dyaplex_playback_gate else None,
                                         'animation_affect_mode':a.affect_mode if a.path == 'a2f' else None,
                                         'dialogue':dialogue if a.path == 'a2f' else None,
                                         'a2f_experimental_right_pad_ms':a.experimental_right_pad_ms if a.path == 'a2f' else None,
                                         'ort_threads':a.threads if a.path == 'a2f' else None,
                                         'warm_start':a.warm_start if a.path == 'a2f' else None,
                                         'noise_prefetch':a.prefetch_noise if a.path == 'a2f' else None,
                                         'listener':a.listener if a.path == 'a2f' else None,
                                         'gaze_cues_sha256': file_digest(a.gaze_cues) if a.gaze_cues else None,
                                         'uncertainty':'Conversation means and observed range; three groups are insufficient for stable intervals.'})
    with (a.out/'metrics.csv').open('w', newline='') as f:
        w=csv.writer(f); w.writerow(['pair','agent','phase',*keys])
        for row in rows:
            for phase,data in row['phase_metrics'].items():
                w.writerow([row['pair'],row['agent'],phase,*[data.get(k) for k in keys]])


if __name__ == '__main__':
    main()
