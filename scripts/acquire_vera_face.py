"""Fetch pinned VERA model files and selected Seamless audio for authorized research."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speech_ai.model_assets import (A2E_LICENSE, A2E_RELEASE, A2E_RUNTIME_ASSETS, PERSONAPLEX_LM,
                                    PERSONAPLEX_RELEASE, verify_asset)

A2F = ROOT / 'nvidia-audio2face-audio2emotion'
REV = 'b74132732fd9a9d29b237bec193ded64c9745e91'
A2F_FILES = ('README.md', 'network_info.json', 'model_config_Claire.json', 'model_data_Claire.npz',
             'bs_skin_config_Claire.json', 'bs_skin_Claire.npz', 'bs_skin_Mark.npz', 'network.onnx')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, path, size=None, digest=None):
    if path.is_file() and (size is None or path.stat().st_size == size) and (digest is None or sha(path) == digest):
        return
    if size is not None and shutil.disk_usage(ROOT).free < 2 * size + 2**30:
        raise RuntimeError(f'Insufficient data-disk headroom for {path.name}')
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.download')
    bounded = [] if size is None else ['--max-filesize', str(size)]
    subprocess.run(['curl', '-fsSL', '--retry', '2', '--connect-timeout', '20', '--max-time', '900', *bounded,
                    '-o', str(pending), url], check=True)
    if size is not None and pending.stat().st_size != size or digest is not None and sha(pending) != digest:
        raise ValueError(f'Invalid size or hash for {path.name}')
    pending.replace(path)
    print(path.resolve().relative_to(ROOT), path.stat().st_size, sha(path), flush=True)


def audio_url(split, fid):
    return f'https://dl.fbaipublicfiles.com/seamless_interaction/naturalistic/{split}/audio/{fid}.wav'


def acquire_audio(audio_root, item):
    source = audio_root / item['fid'] / 'audio-original.wav'
    if 'bytes' in item and source.exists() and source.stat().st_size != item['bytes']:
        raise ValueError(f'{item["fid"]}: an existing recording differs from the official byte count')
    fetch(item['url'], source, item.get('bytes'))
    output = source.with_name('audio-16k.wav')
    if not output.exists():
        temp = output.with_name('audio-16k.tmp.wav')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(source), '-ac', '1', '-ar', '16000',
                        '-c:a', 'pcm_s16le', str(temp)], check=True)
        temp.replace(output)
    print(output.resolve().relative_to(ROOT), output.stat().st_size, sha(output), flush=True)


def planned_audio(args, suite):
    """Check the complete bounded expansion before fetching any of its recordings."""
    expansion = suite['expansion']
    rows = suite['pairs'][expansion['initial_pairs']:]
    items = [{'pair': row['pair'], 'fid': fid, 'url': audio_url(row['official_split'], fid)}
             for row in rows for fid in row['participants']]
    suite_sha = sha(args.suite)
    cap = expansion['raw_audio_budget_mib'] * 2**20
    if args.audio_probe_only:
        def probe(item):
            with urlopen(Request(item['url'], method='HEAD'), timeout=20) as response:
                size = int(response.headers['Content-Length'])
                if response.status != 200 or size <= 0:
                    raise ValueError(f'Unexpected source metadata for {item["fid"]}')
                return {**item, 'bytes': size, 'etag': response.headers.get('ETag'),
                        'last_modified': response.headers.get('Last-Modified')}

        with ThreadPoolExecutor(max_workers=args.audio_workers) as pool:
            records = list(pool.map(probe, items))
        total = sum(item['bytes'] for item in records)
        if total > cap or shutil.disk_usage(ROOT).free < 2 * total + 2**30:
            raise ValueError('Expansion exceeds its audio budget or data-disk headroom')
        report = {'suite_sha256': suite_sha, 'raw_bytes': total, 'budget_bytes': cap, 'files': records}
        with args.audio_plan.open('x') as output:
            json.dump(report, output, indent=2)
            output.write('\n')
        print(f'Checked {len(records)} recordings and {total} raw bytes, no downloads started', flush=True)
        return
    plan = json.loads(args.audio_plan.read_text())
    records = plan['files']
    expected = {(x['pair'], x['fid'], x['url']) for x in items}
    if (plan['suite_sha256'] != suite_sha or len(records) != len(items)
            or {(x['pair'], x['fid'], x['url']) for x in records} != expected
            or sum(x['bytes'] for x in records) != plan['raw_bytes'] or plan['raw_bytes'] > cap
            or any(type(x['bytes']) is not int or x['bytes'] <= 0 for x in records)):
        raise ValueError('The remote audio plan does not match the selected expansion')
    subset = set(args.pair or [row['pair'] for row in rows])
    if not subset <= {row['pair'] for row in rows}:
        raise ValueError('Audio plan can fetch only its selected additions')
    records = [x for x in records if x['pair'] in subset]
    print(f'Fetching or reusing {len(records)} planned recordings', flush=True)
    with ThreadPoolExecutor(max_workers=args.audio_workers) as pool:
        list(pool.map(lambda item: acquire_audio(args.audio_root, item), records))


def licensed(target, lm_only=False):
    from huggingface_hub import HfApi, hf_hub_download, get_token
    from dyaplex.vendor import PERSONAPLEX_TOKENIZERS

    if not get_token():
        raise SystemExit('An authorized local Hugging Face credential is required for this gated model.')
    if target == 'a2e':
        repo, revision = A2E_RELEASE
        pins = {**A2E_LICENSE, **A2E_RUNTIME_ASSETS}
        local = A2F / 'models' / 'Audio2Emotion-v3.0'
    else:
        repo, revision = PERSONAPLEX_RELEASE
        pins = dict(PERSONAPLEX_LM)
        if not lm_only:
            pins.update({name: (size, 'sha256', digest) for name, (size, digest) in PERSONAPLEX_TOKENIZERS.items()})
        local = None
    model = HfApi().model_info(repo, revision=revision, files_metadata=True, token=True)
    if model.sha != revision:
        raise ValueError(f'{repo}: unexpected release revision')
    assets = {x.rfilename: x for x in model.siblings}
    for name, (size, algorithm, digest) in pins.items():
        entry = assets[name]
        published = entry.blob_id if algorithm == 'git_blob_sha1' else (entry.lfs.sha256 if entry.lfs else None)
        if entry.size != size or published != digest:
            raise ValueError(f'{repo}: published identity differs from the pin for {name}')
    # HfHub downloads in the configured checkout-local cache. Budget for staging as well as final data.
    if shutil.disk_usage(ROOT).free < 2 * sum(pin[0] for pin in pins.values()) + 2**30:
        raise RuntimeError('Insufficient free space for licensed assets')
    for name, pin in pins.items():
        path = Path(hf_hub_download(repo, name, revision=revision, token=True, local_dir=local))
        print(repo, revision, name, json.dumps(verify_asset(path, pin)), flush=True)


def public_tokenizers(out):
    from dyaplex.vendor import KYUTAI_TOKENIZER_RELEASE, PERSONAPLEX_CHECKPOINT, PERSONAPLEX_TOKENIZERS

    source, release = KYUTAI_TOKENIZER_RELEASE
    evidence = []
    for repo, revision in (PERSONAPLEX_CHECKPOINT, KYUTAI_TOKENIZER_RELEASE):
        with urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=20) as rsp:
            model = json.load(rsp)
        assets = {x['rfilename']: x for x in model['siblings']}
        if model['sha'] != revision:
            raise ValueError(f'{repo}: unexpected release revision')
        for name, (size, digest) in PERSONAPLEX_TOKENIZERS.items():
            asset = assets[name]
            if asset['size'] != size or asset['lfs']['sha256'] != digest:
                raise ValueError(f'{repo}: tokenizer identity differs from the pinned PersonaPlex frontend')
        evidence.append({'repo': repo, 'revision': revision, 'gated': model['gated'],
                         'license': model['cardData']['license']})
    if evidence[1]['gated'] or evidence[1]['license'] != 'cc-by-4.0':
        raise ValueError('The Kyutai tokenizer source must be a public CC BY 4.0 release')
    for name, (size, digest) in PERSONAPLEX_TOKENIZERS.items():
        fetch(f'https://huggingface.co/{source}/resolve/{release}/{name}', out / name, size, digest)
    receipt = out / 'provenance.json'
    receipt.write_text(json.dumps({'published_by': evidence[1], 'matches_release': evidence[0],
                                   'assets': {n: {'bytes': s, 'sha256': h} for n, (s, h) in PERSONAPLEX_TOKENIZERS.items()}},
                                  indent=2) + '\n')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('target', choices=('a2f', 'audio', 'a2e', 'personaplex', 'personaplex-tokenizers'))
    p.add_argument('--tokenizer-dir', type=Path, default=ROOT / 'data' / 'models' / 'personaplex-tokenizers')
    p.add_argument('--lm-only', action='store_true', help='PersonaPlex only: fetch the gated LM with tokenizers already staged')
    p.add_argument('--suite', type=Path)
    p.add_argument('--audio-root', type=Path)
    p.add_argument('--audio-plan', type=Path, help='Size-checked plan for an expanded Seamless selection')
    p.add_argument('--audio-probe-only', action='store_true', help='Write the audio plan without downloading recordings')
    p.add_argument('--audio-workers', type=int, choices=range(1, 5), default=1)
    p.add_argument('--pair', action='append', help='Acquire only these covered pair IDs from the expansion plan')
    args = p.parse_args()
    if args.lm_only and args.target != 'personaplex':
        p.error('--lm-only requires the personaplex target')
    if args.target == 'personaplex-tokenizers':
        public_tokenizers(args.tokenizer_dir)
        return
    if args.target in ('a2e', 'personaplex'):
        licensed(args.target, args.lm_only)
        return
    if args.target == 'a2f':
        slug = 'nvidia/Audio2Face-3D-v3.0'
        with urlopen(f'https://huggingface.co/api/models/{slug}/revision/{REV}?blobs=true', timeout=20) as response:
            sizes = {row['rfilename']: row for row in json.load(response)['siblings']}
        for name in A2F_FILES:
            row = sizes[name]
            fetch(f'https://huggingface.co/{slug}/resolve/{REV}/{name}', A2F / 'models' / slug.split('/')[1] / name,
                  row['size'], (row.get('lfs') or {}).get('sha256'))
        return
    if args.suite is None or args.audio_root is None:
        p.error('audio requires --suite and --audio-root')
    suite = json.loads(args.suite.read_text())
    if args.audio_plan is not None:
        planned_audio(args, suite)
        return
    if args.audio_probe_only or args.pair:
        p.error('--audio-plan is required for the audio probe or a subset fetch')
    for name in ('Claire_neutral.wav', 'Claire_anger.wav'):
        fetch(f'https://raw.githubusercontent.com/NVIDIA/Audio2Face-3D-Samples/{suite["sample_revision"]}/example_audio/{name}',
              args.audio_root / 'samples' / name)
    for pair in suite['pairs']:
        for fid in pair['participants']:
            acquire_audio(args.audio_root, {'fid': fid, 'url': audio_url(pair['official_split'], fid)})


if __name__ == '__main__':
    main()
