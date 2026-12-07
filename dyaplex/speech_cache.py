"""Capture bounded role-ordered frozen speech states in a job separate from motion training."""

import argparse
from dataclasses import asdict, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import time

import torch

from . import config as C
from . import streams as ST
from .face_data import atomic_write, write_json
from .layout import FACE
from .prepare import split_pairs
from .tower_data import SpeechTower
from .vendor import PERSONAPLEX_CHECKPOINT, verify
from speech_ai.artifacts import file_digest
from speech_ai.model_assets import PERSONAPLEX_LM


def identity(prepared, config, speech, context):
    tower = C.CONFIGS[config]['tower']
    prompt = ST.prompt(prepared)
    expected = 'real' if config == 'face-pilot' else 'tiny-standin'
    if (prompt['mode'] != expected or prompt.get('schema') != 2 or prompt.get('mimi_batch')
            or prompt['checkpoint'] != list(PERSONAPLEX_CHECKPOINT)):
        raise ValueError('Expected a canonical prepared stream generation for the selected speech config')
    if config == 'face-pilot':
        ST.require_causal_frontend(prompt)
        ST.require_fixed_voice(prepared, prompt)
    record = {'config': config, 'speech_config': asdict(speech), 'context_frames': context,
            'layer_indices': list(tower.speech_layers), 'state_width': tower.speech_dim,
            'dtype': 'torch.bfloat16' if config == 'face-pilot' else 'torch.float32',
            'prompt_sha256': file_digest(prepared / 'streams/prompt.json'),
            'manifest_sha256': file_digest(prepared / 'manifest.csv'), 'method': 'teacher_forced_chunk_prefix',
            'persona_source_revision': verify(('personaplex',))['personaplex'],
            'persona_checkpoint': list(PERSONAPLEX_CHECKPOINT) if config == 'face-pilot' else None,
            'fixture_lm_seed': None if config == 'face-pilot' else 0}
    if config == 'face-pilot':
        record['persona_model_sha256'] = PERSONAPLEX_LM['model.safetensors'][2]
    return record


def layout_plan(prepared, config, speech, chunk_frames, splits, limit):
    info = identity(prepared, config, speech, chunk_frames)
    prompt = ST.prompt(prepared)['text_prompt']
    selected = [(split, key, a, b) for split in splits for key, a, b in split_pairs(prepared, split)[:limit]]
    ids = sorted({fid for _, _, a, b in selected for fid in (a, b)})
    streams = {fid: ST.validated_load(prepared, fid) for fid in ids}
    roles = []
    for split, pair, a, b in selected:
        for user, agent in ((a, b), (b, a)):
            total = min(streams[p]['audio'].shape[1] for p in (user, agent))
            prefix = streams[agent]['voice'].shape[1] + 2 * speech.silence_frames + len(prompt)
            stride = min(chunk_frames, speech.context - prefix)
            if stride < C.CONFIGS[config]['tower'].window_tokens // FACE.step:
                raise ValueError(f'{agent}: no room for a motion window in the speech context')
            roles.append({'split': split, 'pair': pair, 'user': user, 'agent': agent, 'frames': total,
                          'prefix_frames': prefix, 'stride': stride})
    if not roles:
        raise ValueError('No selected speech roles in the prepared splits')
    if len({(role['user'], role['agent']) for role in roles}) != len(roles):
        raise ValueError('Duplicate role in the planned speech cache')
    chunks = sum(math.ceil(role['frames'] / role['stride']) for role in roles)
    payload = sum(role['frames'] for role in roles) * len(info['layer_indices']) * info['state_width']
    payload *= 2 if info['dtype'] == 'torch.bfloat16' else 4
    return {'schema': 1, 'identity': info, 'roles': roles, 'chunks': chunks, 'payload_bytes': payload,
            'estimated_bytes': payload + 16384 * chunks,
            'streams_sha256': {p: file_digest(prepared / 'streams' / f'{p}.npz') for p in ids}}, streams


def check_tensor(data, ident, frames):
    shape = (len(ident['layer_indices']), frames, ident['state_width'])
    if data.shape != shape or str(data.dtype) != ident['dtype'] or not bool(torch.isfinite(data).all()):
        raise ValueError(f'Invalid cached speech tensor for {shape}, {ident["dtype"]}')


class CachedSpeechTower:
    """Supply slices of the exact role/chunk prefix that an online training call would use."""

    def __init__(self, path, prepared, config, scfg, context):
        self.path = path
        self.manifest = json.loads((path / 'index.json').read_text())
        plan = self.manifest['plan']
        self.info = identity(prepared, config, scfg, context)
        if plan['schema'] != 1 or plan['identity'] != self.info:
            raise ValueError('Speech cache generation differs from this run configuration or source manifest')
        self.roles = {(r['user'], r['agent']): r for r in plan['roles']}
        self.chunks = self.manifest['chunks']
        expected_chunks = {f'{r["user"]}--{r["agent"]}--{start:06d}' for r in self.roles.values()
                           for start in range(0, r['frames'], r['stride'])}
        if self.chunks.keys() != expected_chunks or any(not (path / f'{name}.pt').is_file() for name in expected_chunks):
            raise ValueError('Speech cache is incomplete')
        for pid, digest in plan['streams_sha256'].items():
            if file_digest(prepared / 'streams' / f'{pid}.npz') != digest:
                raise ValueError(f'{pid}: speech streams changed since state capture')
        self.cfg, self.context = scfg, scfg.context
        self.text_prompt = ST.prompt(prepared)['text_prompt']

    def prompt_frames(self, voice):
        return voice.shape[1] + 2 * self.cfg.silence_frames + len(self.text_prompt)

    def require_items(self, items):
        for item in items:
            match = self.roles.get((item.user, item.agent))
            if (match is None or item.frames > match['frames']
                    or any(lo % match['stride'] or hi - lo > match['stride'] for lo, hi in item.chunks)):
                raise ValueError(f'Missing cached speech contexts for {item.pair}, agent {item.agent}')

    @lru_cache(maxsize=2)
    def _chunk(self, name, frames):
        path = self.path / f'{name}.pt'
        if file_digest(path) != self.chunks[name]:
            raise ValueError(f'Modified cached speech chunk {name}')
        data = torch.load(path, map_location='cpu', weights_only=True)
        check_tensor(data, self.info, frames)
        return data

    def states(self, agent, user, c0, c1, *, role=None):
        match = self.roles.get(role)
        if not match or not 0 <= c0 < c1 or c0 % match['stride']:
            raise ValueError('Speech role or absolute chunk start is unavailable in this cache')
        end = min(match['frames'], c0 + match['stride'])
        if c1 > end:
            raise ValueError('Requested speech frames cross or exceed the available cached chunk')
        name = f'{role[0]}--{role[1]}--{c0:06d}'
        return self._chunk(name, end - c0)[:, :c1 - c0]


def build(a, speech_cfg, plan, participants):
    from .train_tower import speech_lm

    dev = torch.device(a.device)
    if dev.type == 'cuda':
        if torch.cuda.device_count() != 1:
            raise ValueError('Speech capture requires a single visible GPU')
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ident = plan['identity']
    tf32 = dev.type == 'cuda' and torch.backends.cuda.matmul.allow_tf32
    capture = {'provider': str(dev), 'torch': torch.__version__, 'cuda_matmul_tf32': tf32,
               'device_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None}
    a.out.mkdir(parents=True, exist_ok=a.resume)
    plan_path = a.out / 'plan.json'
    capture_path = a.out / 'capture.json'
    if plan_path.exists():
        if (json.loads(plan_path.read_text()) != plan or not capture_path.is_file()
                or json.loads(capture_path.read_text()) != capture or (a.out / 'index.json').exists()):
            raise ValueError('Resume needs a matching incomplete speech cache')
    else:
        if any(a.out.glob('*.pt')):
            raise ValueError('Speech cache contains tensors without a capture plan')
        write_json(capture_path, capture)
        write_json(plan_path, plan)
    started = time.perf_counter()
    lm = speech_lm(a.config, dev)
    tower = SpeechTower(lm, speech_cfg, ST.prompt(a.prepared)['text_prompt'], ident['layer_indices'])
    if tower.context != speech_cfg.context:
        raise ValueError('Frozen LM context differs from the bounded cache plan')
    records, parity, reused = {}, [], 0
    prefix_tolerance = .02 if ident['dtype'] == 'torch.bfloat16' else (1e-3 if tf32 else 1e-5)
    for role in plan['roles']:
        user, agent = role['user'], role['agent']
        for start in range(0, role['frames'], role['stride']):
            end = min(role['frames'], start + role['stride'])
            name = f'{user}--{agent}--{start:06d}'
            target = a.out / f'{name}.pt'
            sidecar = target.with_suffix('.json')
            if a.resume and target.is_file() and sidecar.is_file():
                digest = file_digest(target)
                if json.loads(sidecar.read_text()) != digest:
                    raise ValueError(f'Resume found a corrupt speech chunk {name}')
                hidden = torch.load(target, map_location='cpu', weights_only=True)
                reused += 1
            else:
                hidden = tower.states(participants[agent], participants[user], start, end).cpu().contiguous()
                check_tensor(hidden, ident, end - start)
                atomic_write(target, lambda file: torch.save(hidden, file))
                digest = file_digest(target)
                write_json(sidecar, digest)
            check_tensor(hidden, ident, end - start)
            records[name] = digest
            if start == 0 and end > 1:
                short = tower.states(participants[agent], participants[user], start, end // 2).cpu().float()
                ref = hidden[:, :short.shape[1]].float()
                error = (short - ref).flatten(1).norm(dim=1) / ref.flatten(1).norm(dim=1).clamp_min(1e-9)
                maximum = float(error.max())
                if not math.isfinite(maximum) or maximum > prefix_tolerance:
                    raise ValueError(f'Cached state prefix validation failed for {name}: {maximum}')
                parity.append({'user': user, 'agent': agent, 'max_layer_relative_l2': maximum,
                               'checked_prefix_frames': short.shape[1]})
        print(json.dumps({'role': [user, agent], 'role_frames': role['frames'], 'chunks_saved': len(records),
                          'elapsed_s': time.perf_counter() - started}), flush=True)
    report = {'plan': plan, 'chunks': records, 'first_chunk_prefix_checks': parity,
              'prefix_relative_l2_tolerance': prefix_tolerance, 'reused_chunks': reused, **capture,
              'wall_s': time.perf_counter() - started}
    if dev.type == 'cuda':
        report['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        report['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
    write_json(a.out / 'index.json', report)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--config', choices=('face-pilot', 'face-fixture'), default='face-pilot')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--speech-context-frames', type=int, default=64)
    p.add_argument('--state-offset', type=int, choices=C.CAUSAL_STATE_OFFSETS, default=0)
    p.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    p.add_argument('--limit-pairs', type=int)
    p.add_argument('--max-gib', type=float, required=True, help='Reject plans larger than this many GiB before loading weights')
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(argv)
    if not math.isfinite(a.max_gib) or a.max_gib <= 0 or a.speech_context_frames <= 0:
        p.error('Positive cache size and context bounds are required')
    if len(set(a.splits)) != len(a.splits) or a.limit_pairs is not None and a.limit_pairs <= 0:
        p.error('Unique splits and a positive pair limit are required')
    if a.config == 'face-pilot' and a.device != 'cuda' and not a.plan_only:
        p.error('Released PersonaPlex capture uses one CUDA device')
    cfg = replace(C.CONFIGS[a.config]['speech'], state_offset=a.state_offset)
    plan, participants = layout_plan(a.prepared, a.config, cfg, a.speech_context_frames, a.splits, a.limit_pairs)
    print(json.dumps(plan, indent=2), flush=True)
    if plan['estimated_bytes'] > a.max_gib * 2**30:
        raise ValueError('Requested role cache exceeds --max-gib')
    if not a.plan_only:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(a.out.parent).free < plan['estimated_bytes'] + 2**30:
            raise ValueError('Insufficient data-disk headroom for the requested role cache')
        build(a, cfg, plan, participants)


if __name__ == '__main__':
    main()
