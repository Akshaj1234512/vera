"""Audit the transferred Face RVQ and caches on CPU using the frozen cohort."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dyaplex import config as C
from dyaplex.codec_train import load_codecs
from dyaplex.face_data import write_json
from dyaplex.prepare import load_meta, load_norm, load_valid
from dyaplex.rotations import rotation_6d_to_axis_angle
from speech_ai.artifacts import file_digest
from speech_ai.human import SEAMLESS_AUS


def inventory(prepared):
    rows = list(csv.DictReader((prepared / 'manifest.csv').open()))
    kept = [r for r in rows if r['kept'] == 'True']
    splits = defaultdict(list)
    bad = {}
    for path in sorted((prepared / 'streams').glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {'audio', 'voice', 'text'}:
                bad[path.stem] = 'unexpected keys'
                continue
            a, v, t = data['audio'], data['voice'], data['text']
            if a.shape[0] != 8 or v.shape[0] != 8 or t.shape != (a.shape[1],):
                bad[path.stem] = 'invalid dimensions'
            if min(a.min(), v.min(), t.min()) < 0 or max(a.max(), v.max()) >= 2048 or t.max() >= 32000:
                bad[path.stem] = 'invalid token range'
    raw_ids = {}
    for row in kept:
        splits[row['split']].append(row)
    stats = {}
    for split, pp in splits.items():
        raw_ids[split] = {r[k].rsplit('_', 1)[1] for r in pp for k in 'ab'}
        stats[split] = {'pairs':len(pp), 'faus_ok':sum(r['face_codec_ok']=='True' for r in pp),
                        'frames25':sum(int(r['frames25']) for r in pp), 'pair_hours':sum(int(r['frames25']) for r in pp) / 25 / 3600,
                        'both_legacy_caches':sum(all((prepared/'streams'/f'{r[k]}.npz').exists() for k in 'ab') for r in pp)}
    all_archives = list((prepared / 'streams').glob('*.npz'))
    excluded = [r['pair'] for r in kept if any(not (prepared/'streams'/f'{r[k]}.npz').exists() for k in 'ab')]
    return {'manifest_sha256':file_digest(prepared / 'manifest.csv'), 'pairs':len(rows), 'kept_pairs':len(kept),
            'face_sources':dict(Counter(load_meta(prepared, r[k])['stats']['face_source'] for r in kept for k in 'ab')),
            'legacy_stream_archives':len(all_archives), 'legacy_bad_archives':bad, 'legacy_excluded_incomplete_pairs':excluded,
            'legacy_prompt_exists':(prepared/'streams/prompt.json').is_file(), 'splits':stats,
            'cross_split_suffix_overlaps':{a+'-'+b:sorted(raw_ids[a] & raw_ids[b]) for a,b in [('train','val'),('train','test'),('val','test')]}}


def checkpoint_info(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    out = {'sha256':file_digest(path), 'keys':sorted(ck), 'iteration':ck.get('iter'), 'best':ck.get('held_recon', ck.get('best'))}
    if 'config' in ck:
        out['config'] = ck['config']
    if 'ema' in ck:
        out['ema_shapes'] = [(list(a.shape), list(b.shape)) for a,b in ck['ema']]
        out['optimizer_states'] = len(ck['opt']['state'])
        out['scheduler'] = ck['sched']
    return out


@torch.no_grad()
def audit(prepared, codec_dir, suite):
    model = load_codecs(codec_dir, 'cpu', ('face','upper'))['face']
    norm = load_norm(prepared)['face']
    stats, codebooks = [], [Counter() for _ in range(4)]
    for pair in suite['pairs']:
        if pair['split'] != 'test':
            continue
        for fid in pair['participants']:
            w = pair['windows'][0]
            lo, n = round(w['start_s']*25), int(w['seconds']*25)
            raw = np.load(prepared/'parts'/'face'/f'{fid}.npy')[lo:lo+n].astype(np.float32)
            valid = load_valid(prepared,fid)['face'][lo:lo+n]
            x = (raw - norm['mean']) / norm['std']
            x[~valid] = 0
            codes = model.encode(torch.as_tensor(x[None]))
            normalized = model.decode(codes)[0].numpy()
            reconstructed = normalized * norm['std'] + norm['mean']
            for j, counts in enumerate(codebooks):
                counts.update(codes[0,valid.reshape(-1,2).all(1),j].tolist())
            delta = np.abs(x - normalized)
            jm = rotation_6d_to_axis_angle(raw[:, :6])[:,0]
            jp = rotation_6d_to_axis_angle(reconstructed[:, :6])[:,0]
            next_ok = valid[1:] & valid[:-1]
            prefix = 64
            clean = model.encode(torch.as_tensor(x[None,:prefix]))
            pred_prefix = model.decode(clean)[0].numpy()
            # The decoder's bounded history must match its full-prefix result once the support is covered.
            short = model.decode(codes[:,-32:])[0,-2:].numpy()
            stats.append({'fid':fid, 'frames':n, 'valid_frames':int(valid.sum()), 'normalized_smooth_l1':float(np.where(delta<1, .5*delta**2, delta-.5)[valid].mean()),
                          'jaw_mae_deg':float(np.degrees(np.abs(jp[valid]-jm[valid]).mean())),
                          'jaw_velocity_mae_deg_s':float(25*np.degrees(np.abs(np.diff(jp)[next_ok]-np.diff(jm)[next_ok]).mean())),
                          'jaw_shift_mae_deg':{str(k):float(np.degrees(np.abs(np.roll(jp,k)-jm)[valid & np.roll(valid,k)][abs(k):(-abs(k) or None)].mean())) for k in (-2,-1,0,1,2)},
                          'au_mae':dict(zip(SEAMLESS_AUS,np.abs(reconstructed[valid,6:6+len(SEAMLESS_AUS)]-raw[valid,6:6+len(SEAMLESS_AUS)]).mean(0).tolist())),
                          'encoder_prefix_equal':bool(torch.equal(clean,codes[:,:prefix//2])),
                          'decoder_prefix_max':float(np.abs(pred_prefix-normalized[:prefix]).max()),
                          'decoder_32_token_history_max':float(np.abs(short-normalized[-2:]).max())})
    occupancy = []
    for c in codebooks:
        p = np.array(list(c.values())) / c.total()
        occupancy.append({'unique_codes':len(c), 'fraction':len(c)/1024, 'perplexity':float(np.exp(-np.sum(p*np.log(p))))})
    return {'clips':stats,'occupancy':occupancy}


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ('prepared','codecs','suite','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    report = {'inventory':inventory(a.prepared), 'checkpoints':{name:checkpoint_info(a.codecs/(name+'.pt'))
              for name in ('face','face_last','upper','upper_last')}, 'face_codec':audit(a.prepared,a.codecs,json.loads(a.suite.read_text()))}
    write_json(a.out,report)


if __name__ == '__main__':
    main()
