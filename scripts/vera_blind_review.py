"""Build a blinded, source-matched review of realized VERA facial animation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'nvidia-audio2face-audio2emotion')]
from dyaplex.face_data import write_json
from speech_ai.artifacts import file_digest
from speech_ai.embodiment import CHANNELS

ARMS = {'A2F v3.0, A2E off': 'heldout-cpu-paced', 'Loudness-driven jaw': 'heldout-loudness',
        'Static neutral': 'heldout-neutral'}
PHASES = ('speaking', 'listening', 'overlap', 'silence')
SCALES = ('lip_sync', 'expressivity', 'naturalness', 'appropriateness', 'turn_motion_timing')
SHEET_FIELDS = ('clip_code', 'rater_id', *SCALES, 'notes')
FPS, SIM_FPS, SR, SECONDS, SIZE = 20, 60, 16000, 5, 256


def clip_source(run):
    wav, rate = sf.read(run / 'playback.wav', dtype='int16', always_2d=True)
    if rate != SR or wav.shape[1] != 2:
        raise ValueError(f'{run}: missing shared two-channel playback')
    with np.load(run / 'control.npz') as data:
        return wav, float(data['hold_s']), data['time_s'].copy()


def role_window(run, hold):
    with np.load(run / 'control.npz') as data:
        phases = data['phases']
    start = round(hold * FPS)
    n = SECONDS * FPS
    # Search the frozen 30-second role using only the admitted audio phase.
    counts = np.column_stack([np.convolve(phases[start:] == phase, np.ones(n, dtype=int), 'valid') for phase in PHASES])
    rank = max(range(len(counts)), key=lambda i: (counts[i, :3].min(), counts[i, 0] + counts[i, 2], -i))
    if counts[rank, :3].min() <= 0:
        raise ValueError(f'{run}: each phase must be represented for the selected rating criteria')
    return start + rank, {phase: int(count) for phase, count in zip(PHASES, counts[rank])}


def plan(a):
    suite = json.loads(a.suite.read_text())
    rng = np.random.default_rng(a.seed)
    clips, by_role = {}, []
    for pair in (row for row in suite['pairs'] if row['split'] == 'test'):
        for agent, partner in pair['role_orders']:
            reference = a.run / next(iter(ARMS.values())) / agent
            pcm, hold, clock = clip_source(reference)
            start, phases = role_window(reference, hold)
            start_sample = start * SR // FPS
            excerpt = pcm[start_sample:start_sample + SECONDS * SR]
            if len(excerpt) != SECONDS * SR:
                raise ValueError(f'{reference}: clipped rating audio')
            audio_hash = hashlib.sha256(excerpt.astype('<i2', copy=False).tobytes()).hexdigest()
            group = []
            for arm, name in ARMS.items():
                run = a.run / name / agent
                metrics = json.loads((run / 'metrics.json').read_text())
                if name == 'heldout-cpu-paced':
                    if metrics['provider'] != 'cpu' or metrics['identity'] != 'Claire' or metrics['a2e_requested']:
                        raise ValueError(f'{run}: expected the verified Claire CPU run with A2E off')
                elif metrics['source']['baseline'] != name.removeprefix('heldout-'):
                    raise ValueError(f'{run}: unexpected baseline provenance')
                other, other_hold, other_clock = clip_source(run)
                if other_hold != hold or not np.array_equal(pcm, other) or not np.array_equal(clock, other_clock):
                    raise ValueError(f'{run}: unmatched playback or clock')
                code = rng.bytes(6).hex()
                if code in clips:
                    raise ValueError('Duplicate opaque clip code')
                clips[code] = {'condition': arm, 'conversation': pair['pair'], 'agent': agent, 'partner': partner,
                               'phase_frames_20hz': phases, 'display_start_frame_20hz': start,
                               'source_start_s': pair['windows'][0]['start_s'] + start / FPS - hold,
                               'excerpt_pcm_sha256': audio_hash, 'run': os.path.relpath(run, a.packet / 'organizer'),
                               'simulation_sha256': file_digest(run / 'simulation.npz')}
                group.append(code)
            order = list(np.asarray(group)[rng.permutation(len(group))])
            by_role.append(order)
    if len(by_role) != 6:
        raise ValueError('Expected three independent frozen conversations with both role assignments')
    forms = {}
    for form in range(len(ARMS)):
        order = []
        for round_no in range(len(ARMS)):
            round_codes = [group[(form + round_no) % len(group)] for group in by_role]
            round_codes = list(np.asarray(round_codes)[rng.permutation(len(round_codes))])
            if order and clips[order[-1]]['agent'] == clips[round_codes[0]]['agent']:
                round_codes[0], round_codes[1] = round_codes[1], round_codes[0]
            order.extend(round_codes)
        forms[chr(ord('A') + form)] = order
    a.packet.mkdir(parents=True, exist_ok=False)
    (a.packet / 'organizer').mkdir()
    write_json(a.packet / 'organizer' / 'plan.json', {
        'frozen_suite_sha256': file_digest(a.suite), 'seed': a.seed, 'motion': 'independently realized MuJoCo qpos',
        'camera': 'front', 'frames_per_second': FPS, 'seconds': SECONDS, 'height_width': SIZE,
        'render_flags': {'shadow': False, 'reflection': False}, 'groups': by_role, 'forms': forms, 'clips': clips})
    print(f'Saved {len(by_role)} matched roles and {len(clips)} planned clips', flush=True)


def load_plan(packet):
    return json.loads((packet / 'organizer' / 'plan.json').read_text())


def render(a):
    from rig import CAMERAS, Rig

    data = load_plan(a.packet)['clips'][a.code]
    run = a.packet / 'organizer' / data['run']
    if file_digest(run / 'simulation.npz') != data['simulation_sha256']:
        raise ValueError(f'{run}: realized trace changed')
    pcm, _, _ = clip_source(run)
    first = data['display_start_frame_20hz']
    samples = pcm[first * SR // FPS:(first + SECONDS * FPS) * SR // FPS]
    if hashlib.sha256(samples.astype('<i2', copy=False).tobytes()).hexdigest() != data['excerpt_pcm_sha256']:
        raise ValueError(f'{run}: audio excerpt changed')
    step = SIM_FPS // FPS
    indices = np.arange(first, first + SECONDS * FPS) * step - 1
    with np.load(run / 'simulation.npz') as sim:
        if list(sim['channels']) != list(CHANNELS) or not np.allclose(sim['time_s'][indices], np.arange(first, first + SECONDS * FPS) / FPS):
            raise ValueError(f'{run}: realized trajectory clock or channels changed')
        measured = sim['realized_q'][indices]
    if not np.isfinite(measured).all():
        raise ValueError('Nonfinite realized trajectory')

    out = a.packet / 'organizer' / 'drafts'
    out.mkdir(exist_ok=True)
    target = out / f'{a.code}.mp4'
    pending = out / f'{a.code}.partial.mp4'
    wav = out / f'{a.code}.wav'
    sf.write(wav, samples, SR, 'PCM_16')
    rig = Rig()
    m, d, mj = rig.model, rig.data, rig.mj
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cfg = CAMERAS['front']
    cam.lookat[:] = cfg['lookat']
    cam.distance, cam.azimuth, cam.elevation = cfg['distance'], cfg['azimuth'], cfg['elevation']
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
           f'{SIZE}x{SIZE}', '-r', str(FPS), '-i', 'pipe:0', '-i', str(wav), '-map', '0:v:0', '-map', '1:a:0',
           '-map_metadata', '-1', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '19',
           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', str(pending)]
    started = time.perf_counter()
    with mj.Renderer(m, height=SIZE, width=SIZE) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as movie:
        for row in measured:
            d.qpos[rig.qadr] = row
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = False
            movie.stdin.write(np.ascontiguousarray(renderer.render()).tobytes())
        movie.stdin.close()
        if movie.wait() != 0:
            raise RuntimeError('FFmpeg render failed')
    media(pending)
    pending.replace(target)
    print(f'{a.code} rendered in {time.perf_counter() - started:.1f} s', flush=True)


def media(mp4):
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(mp4)]))
    video, audio = info['streams']
    if (video['codec_type'] != 'video' or audio['codec_type'] != 'audio'
            or (video['width'], video['height'], int(video['nb_frames'])) != (SIZE, SIZE, FPS * SECONDS)
            or abs(float(video['duration']) - SECONDS) > 1e-6 or abs(float(audio['duration']) - SECONDS) > 1e-6
            or int(audio['sample_rate']) != SR or audio['channels'] != 2 or 'title' in info['format'].get('tags', {})):
        raise ValueError(f'{mp4}: inconsistent duration, format or identifying metadata')
    decoded = subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(mp4), '-map', '0:a:0',
                                       '-f', 's16le', 'pipe:1'])
    if len(decoded) < SECONDS * SR * 2 * 2:
        raise ValueError(f'{mp4}: truncated audio stream')
    return hashlib.sha256(decoded).hexdigest()


REVIEW = """# VERA facial animation review

Use one assigned rating sheet, A, B, or C. Watch the clips in that sheet's order
with headphones at normal speed. The robot is in the left audio channel and its
conversation partner is in the right. Use a reviewer code and complete the sheet
independently. Leave a rating blank when the clip does not provide enough evidence.

Give each visible aspect a score from 1 to 5. Use 1 for poor, 3 for adequate, and
5 for excellent. Use 2 and 4 for intermediate judgments.

- **Lip sync** asks how closely the mouth follows the robot's own speech.
- **Expressivity** asks whether the face uses a suitable amount and variety of motion.
- **Naturalness** asks whether the motion looks coordinated and plausible.
- **Appropriateness** asks whether the motion suits the conversation.
- **Turn motion timing** asks whether visible reactions occur at suitable points
  while the robot speaks or listens, including during overlap and turn changes.

These clips show a simulated face. Return your completed sheet to the study
organizer. Audio excerpts are from the Seamless Interaction Dataset by Meta and
collaborators, resampled and excerpted here for noncommercial research under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
[Dataset and attribution](https://github.com/facebookresearch/seamless_interaction).
"""


def build(a):
    data = load_plan(a.packet)
    organizer = a.packet / 'organizer'
    drafts = organizer / 'drafts'
    drafts.mkdir(exist_ok=True)
    if not 1 <= a.workers <= 3 or a.first_roles is not None and not 1 <= a.first_roles <= len(data['groups']):
        raise ValueError('Use up to three render workers and a valid role limit')
    codes = list(itertools.chain.from_iterable(data['groups'][:a.first_roles]))

    def render_if_needed(code):
        path = drafts / f'{code}.mp4'
        if not path.is_file():
            with (drafts / f'{code}.log').open('a') as log:
                subprocess.run([sys.executable, __file__, 'render', '--packet', str(a.packet), '--code', code],
                               stdout=log, stderr=log, timeout=240, check=True)
        return code, media(path)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        renders = dict(pool.map(render_if_needed, codes))
    for group in data['groups'][:a.first_roles]:
        if len({renders[code] for code in group}) != 1:
            raise ValueError('Identical source PCM did not survive encoding across all conditions')
    write_json(organizer / 'media-check.json', {'clips_verified': len(renders), 'decoded_aac_sha256': renders,
                                               'complete': len(renders) == len(data['clips'])})
    if len(renders) != len(data['clips']):
        print(f'Checkpoint verified for {len(renders)} clips', flush=True)
        return
    review = a.packet / 'review'
    if review.exists():
        raise FileExistsError(f'{review}: existing reviewer packet is preserved')
    staging = a.packet / '.review-building'
    (staging / 'clips').mkdir(parents=True, exist_ok=True)
    for code in renders:
        to = staging / 'clips' / f'{code}.mp4'
        if not to.exists():
            os.link(drafts / to.name, to)
    for form, order in data['forms'].items():
        with (staging / f'rating-sheet-{form}.csv').open('w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            wr.writeheader()
            wr.writerows({'clip_code': code} for code in order)
    (staging / 'README.md').write_text(REVIEW)
    staging.replace(review)
    print(f'Verified {len(renders)} clips and published three blank sheets locally at {review}', flush=True)


def score(a):
    plan = load_plan(a.packet)
    clips = plan['clips']
    ratings = {}
    for sheet in a.response:
        with sheet.open(newline='') as file:
            rows = csv.DictReader(file)
            if not set(SHEET_FIELDS) <= set(rows.fieldnames or ()):
                raise ValueError(f'{sheet}: unexpected reviewer sheet columns')
            for row in rows:
                vals = {scale: row[scale].strip() for scale in SCALES if row[scale].strip()}
                if not vals:
                    continue
                key = row['rater_id'].strip(), row['clip_code'].strip()
                if not key[0] or key[1] not in clips or key in ratings or any(value not in '12345' or len(value) != 1 for value in vals.values()):
                    raise ValueError(f'{sheet}: missing reviewer code, unknown clip, duplicate rating or value outside 1–5')
                ratings[key] = {k: int(value) for k, value in vals.items()}
    ref = next(iter(ARMS))
    conditions = {}
    for baseline in list(ARMS)[1:]:
        paired = {}
        for scale in SCALES:
            cases = {}
            for (rater, code), results in ratings.items():
                item = clips[code]
                if scale in results and item['condition'] in (ref, baseline):
                    cases.setdefault((rater, item['conversation'], item['agent']), {})[item['condition']] = results[scale]
            groups = {}
            for (_, conversation, agent), values in cases.items():
                if len(values) == 2:
                    groups.setdefault(conversation, {}).setdefault(agent, []).append(values[ref] - values[baseline])
            means = {group: float(np.mean([np.mean(v) for v in roles.values()])) for group, roles in groups.items()}
            delta = list(means.values())
            paired[scale] = {'complete_rater_role_pairs': sum(len(v) for roles in groups.values() for v in roles.values()),
                             'conversation_means': means, 'mean_difference': float(np.mean(delta)) if delta else None,
                             'conversation_range': [min(delta), max(delta)] if delta else None}
        conditions[baseline] = paired
    with a.out.open('x') as file:
        json.dump({'reference': ref, 'reviewers': len({rater for rater, _ in ratings}), 'rated_clips': len(ratings),
                   'interpretation': 'Within-reviewer, role-matched score differences, averaged by conversation',
                   'conditions': conditions}, file, indent=2)
        file.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    planned = sub.add_parser('plan')
    planned.add_argument('--run', type=Path, required=True)
    planned.add_argument('--suite', type=Path, required=True)
    planned.add_argument('--seed', type=int, default=20261202)
    built = sub.add_parser('build')
    built.add_argument('--workers', type=int, default=2)
    built.add_argument('--first-roles', type=int)
    single = sub.add_parser('render', help=argparse.SUPPRESS)
    single.add_argument('--code', required=True)
    scored = sub.add_parser('score')
    scored.add_argument('--response', type=Path, required=True, action='append')
    scored.add_argument('--out', type=Path, required=True)
    for mode in (planned, built, single, scored):
        mode.add_argument('--packet', type=Path, required=True)
    a = p.parse_args()
    {'plan': plan, 'build': build, 'render': render, 'score': score}[a.mode](a)


if __name__ == '__main__':
    main()
