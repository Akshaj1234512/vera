"""Local pinned PersonaPlex PCM worker. Stdout carries a private binary pipe protocol."""

import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch

from speech_ai.artifacts import file_digest
from . import config as C
from .speech import LMGen, build_lm, load_frozen_lm, loaders
from .vendor import PERSONAPLEX_CHECKPOINT, personaplex_tokenizer_files, verify


def tiny_mimi():
    """Small random upstream Mimi modules for exercising PCM transport."""
    sr, hz = loaders.SAMPLE_RATE, loaders.FRAME_RATE
    architecture = dict(loaders._seanet_kwargs, dimension=32, n_filters=8)
    attention = dict(loaders._transformer_kwargs, d_model=32, num_heads=4, num_layers=2,
                     input_dimension=32, output_dimensions=[32], dim_feedforward=64)
    encoder = loaders.SEANetEncoder(**architecture)
    return loaders.MimiModel(encoder, loaders.SEANetDecoder(**architecture),
                             loaders.SplitResidualVectorQuantizer(dimension=16, n_q=8, bins=2048,
                                                                 input_dimension=32, output_dimension=32),
                             channels=1, sample_rate=sr, frame_rate=hz, encoder_frame_rate=sr / encoder.hop_length,
                             encoder_transformer=loaders.transformer.ProjectedTransformer(**attention),
                             decoder_transformer=loaders.transformer.ProjectedTransformer(**attention),
                             causal=True, resample_method='conv').eval().requires_grad_(False)


@torch.no_grad()
def serve(a, reader, writer):
    pins = verify(('personaplex',))
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    model_rev = None
    model_release = None
    device = torch.device(a.device)
    if a.fixture:
        lm = build_lm(replace(C.TINY['speech'], num_layers=2), seed=a.seed).requires_grad_(False)
        mimi, prompt = tiny_mimi(), [5, 6]
    else:
        import sentencepiece
        from moshi.offline import wrap_with_system_tags

        _, model_rev = PERSONAPLEX_CHECKPOINT
        if device.type != 'cuda' or torch.cuda.device_count() != 1:
            raise ValueError('Released PCM worker requires one visible CUDA device')
        files = personaplex_tokenizer_files(a.tokenizer_dir, local_files_only=True)
        lm = load_frozen_lm(device)
        model_release = lm.vera_release
        mimi = loaders.get_mimi(files[loaders.MIMI_NAME], device=device).eval().requires_grad_(False)
        tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(files[loaders.TEXT_TOKENIZER_NAME]))
        prompt = tokenizer.encode(wrap_with_system_tags(a.prompt))
    rate, hz = mimi.sample_rate, mimi.frame_rate
    hop = round(rate / hz)
    if (rate, hz, hop) != (24000, 12.5, 1920):
        raise ValueError('Unexpected PersonaPlex PCM format')
    gen = LMGen(lm, device=device, sample_rate=rate, frame_rate=hz,
                audio_silence_frame_cnt=C.SpeechConfig().silence_frames)
    gen.load_voice_prompt(str(a.voice))
    gen.text_prompt_tokens = prompt
    with mimi.streaming(1), gen.streaming(1):
        gen.step_system_prompts(mimi)
        mimi.reset_streaming()
        manifest = {'mode': 'random_weight_fixture' if a.fixture else 'released_checkpoint',
                    'model_revision': model_rev, 'source_revision': pins['personaplex'],
                    'model_release': model_release,
                    'rate': rate, 'hop': hop, 'max_delay_ticks': gen.max_delay, 'device': str(device),
                    'seed': a.seed, 'layers': len(lm.transformer.layers), 'width': lm.dim,
                    'torch': torch.__version__, 'voice_sha256': file_digest(a.voice)}
        data = json.dumps(manifest).encode()
        writer.write(struct.pack('<I', len(data)) + data)
        writer.flush()
        frame = 0
        size = hop * np.dtype('<f4').itemsize
        while (payload := reader.read(size)):
            if len(payload) != size:
                raise ValueError('Partial PCM input block')
            pcm = np.frombuffer(payload, dtype='<f4').copy()
            if not np.isfinite(pcm).all():
                raise ValueError('Nonfinite speech input PCM')
            inp = mimi.encode(torch.as_tensor(pcm[None, None], device=device))[:, :8]
            tokens = gen.step(inp)
            decoded = None if tokens is None else mimi.decode(tokens[:, 1:9])[0, 0].float().cpu().numpy()
            if frame < gen.max_delay:
                writer.write(b'N')
            else:
                if decoded is None or decoded.shape != (hop,) or not np.isfinite(decoded).all():
                    raise RuntimeError('PCM output clock diverged after the PersonaPlex delay')
                writer.write(b'P' + decoded.astype('<f4', copy=False).tobytes())
            writer.flush()
            frame += 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--voice', type=Path, required=True)
    p.add_argument('--prompt', default=C.SpeechConfig().text_prompt)
    p.add_argument('--tokenizer-dir', type=Path, help='local copy of the two hash-verified PersonaPlex tokenizers')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fixture', action='store_true')
    a = p.parse_args()
    if not a.voice.is_file() or a.fixture and a.device != 'cpu':
        p.error('Provide a local approved WAV and use CPU for the random-weight fixture')
    protocol = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        serve(a, sys.stdin.buffer, protocol)


if __name__ == '__main__':
    main()
