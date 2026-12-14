"""Generate two causal PersonaPlex tracks with shared weights and separate streaming states."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
import sentencepiece
import torch

from moshi.models.lm import LMGen
from moshi.offline import wrap_with_system_tags
from moshi.utils.compile import no_compile

from ..speech_features.extract import (
    DATA, DEFAULT_MIMI, DEFAULT_MODEL, MODEL_REVISION, SPEECH_FPS, TEXT_PAD, Extractor, cached, digest,
    save_cache, timelines,
)


ROOT = DATA / "phase6"
TOKENIZER = Path("data/models/personaplex-tokenizers/tokenizer_spm_32k_3.model")
VOICES = DATA / "models/personaplex-voices/models--nvidia--personaplex-7b-v1/snapshots" / MODEL_REVISION / "voices.tgz"
SCENARIOS = [
    ("Book fair", ("NATF2", "NATM1"),
     "You are Maya, planning a small neighborhood book fair with Ben. Open with a brief question about the book table. Ask whether they should bring paper bags. Speak in short turns and allow Ben to answer.",
     "You are Ben, planning a neighborhood book fair with Maya. Let Maya open, listen and respond naturally. Suggest a map and paper bags. Take brief turns and ask a follow-up."),
    ("Camping", ("NATF0", "NATM1"),
     "You are Mia, inviting Sam to a camping trip. Start by checking whether Sam can bring the blue map. Speak casually and pause for replies.",
     "You are Sam, discussing a camping trip with Mia. Listen first, then discuss packing and propose a backup campsite. Briefly interject if you remember an important detail."),
    ("Museum", ("VARF1", "NATM2"),
     "You are Eva, excited about a museum visit with Max. Open by asking which morning is best. Talk like friends, ask questions and wait for responses.",
     "You are Max, visiting a museum with Eva. Speak calmly and suggest meeting by the main entrance. Listen first and mention a brief concern about parking."),
    ("Recipe", ("NATF3", "VARF2"),
     "You are Pat, planning to bake banana bread with Robin. Open with a question about butter. Make short suggestions and allow Robin to disagree.",
     "You are Robin, helping Pat bake banana bread. Let Pat start. Offer a different plan about mixing the batter and take natural pauses."),
    ("Bus route", ("VARM1", "VARM3"),
     "You are Paul, asking Drew how to take a bus to the park. Open with the time you need to arrive. Think aloud briefly, then wait.",
     "You are Drew, helping Paul get to the park. Listen first and give short directions. Briefly jump in if Paul seems to have the stop wrong."),
]


class CapturingLMGen(LMGen):
    def process_transformer_output(self, transformer_out, *args):
        self.last_hidden = transformer_out[:, 0].clone()
        return super().process_transformer_output(transformer_out, *args)


def voice_pair(archive, names):
    voices = []
    with tarfile.open(archive) as file:
        for name in names:
            with file.extractfile(f"voices/{name}.pt") as content:
                voices.append(torch.load(BytesIO(content.read()), weights_only=True, map_location="cpu"))
    lengths = {len(voice["embeddings"]) for voice in voices}
    if len(lengths) != 1:
        raise ValueError(f"Choose voice presets of equal prefix length for lockstep priming: {names}")
    return (torch.cat([voice["embeddings"] for voice in voices], dim=1),
            torch.cat([voice["cache"] for voice in voices], dim=0))


def exchange(gen, silence, steps):
    """Both roles consume the other role's previous emitted row, starting with silence."""
    audio, text, hidden, inputs = [], [], [], []
    incoming = silence
    for _ in range(steps):
        inputs.append(incoming.clone())
        out = gen.step(incoming)
        if out is None:
            raise RuntimeError("PersonaPlex did not emit a row after prompt priming")
        text.append(out[:, :1].clone())
        audio.append(out[:, 1:9].clone())
        hidden.append(gen.last_hidden)
        incoming = audio[-1].flip(0)
    return torch.cat(audio, -1), torch.cat(text, -1)[:, 0], torch.stack(hidden, 1), torch.cat(inputs, -1)


@torch.inference_mode()
def generate(extractor, tokenizer, voices, scenario_id, steps, seed):
    topic, names, *prompts = SCENARIOS[scenario_id] if isinstance(scenario_id, int) else scenario_id
    prefix, cache = voice_pair(voices, names)
    device = extractor.device
    torch.manual_seed(seed)
    gen = CapturingLMGen(extractor.lm, device, sample_rate=24000, audio_silence_frame_cnt=6, check=True)
    ids = [tokenizer.encode(wrap_with_system_tags(prompt)) for prompt in prompts]
    length = max(map(len, ids))
    token_pairs = torch.tensor([row + [TEXT_PAD]*(length-len(row)) for row in ids], device=device).T
    silence = gen._encode_zero_frame().expand(2, -1, -1)
    sine = gen._encode_sine_frame().expand(2, -1, -1)
    pad = torch.full((2,), TEXT_PAD, device=device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    begin = perf_counter()
    with no_compile(), gen.streaming(2):
        for embed in prefix.to(device):
            gen.step_embeddings(embed)
        gen._streaming_state.cache.copy_(cache.to(device))
        for token in [pad]*6 + list(token_pairs) + [pad]*6:
            gen.step(input_tokens=sine, moshi_tokens=silence, text_token=token)
        start = perf_counter()
        codes, text, hidden, inputs = exchange(gen, silence, steps)
        torch.cuda.synchronize(device)
        steps_seconds = perf_counter() - start
    if (not torch.equal(inputs[..., 0], silence[..., 0])
            or not torch.equal(inputs[..., 1:], codes.flip(0)[..., :-1])
            or codes.shape != (2, 8, steps) or not ((codes >= 0) & (codes < 2048)).all()
            or hidden.shape != (2, steps, 4096) or not hidden.isfinite().all()):
        raise ValueError("Cross-feed or native output clock is invalid")
    with no_compile(), extractor.mimi.streaming(2):
        pcm = torch.cat([extractor.mimi.decode(row) for row in codes.split(1, -1)], -1)
    pcm = pcm[:, 0].float().cpu().numpy()
    if pcm.shape != (2, steps*1920) or not np.isfinite(pcm).all():
        raise ValueError("Mimi decoding lost the shared 24 kHz sample clock")
    pcm = np.clip(pcm, -1., 1.)
    audio = np.clip(resample_poly(pcm, 2, 3, axis=-1), -1., 1.).astype(np.float32)
    rms = np.sqrt(np.mean(audio.reshape(2, steps*2, 640)**2, axis=-1))
    speaking = rms >= .01
    tokens = text.cpu().numpy()
    transcript = [tokenizer.decode([int(t) for t in row if t > TEXT_PAD]) for row in tokens]
    metrics = dict(topic=topic, voices=names, prompts=prompts, seed=seed, seconds=steps/SPEECH_FPS,
                   generation_s=perf_counter()-begin, exchange_s=steps_seconds,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                   active_frames=speaking.sum(-1).tolist(), overlap_frames=int(speaking.all(0).sum()),
                   both_quiet_frames=int((~speaking.any(0)).sum()), transcript=transcript)
    arrays = dict(audio=audio, audio_24k=pcm, audio_rate=16000, motion_fps=25, speaking=speaking,
                  tokens=tokens, motion_time_s=np.arange(steps*2)/25)
    native = dict(hidden=hidden.cpu().contiguous(), text_tokens=text.cpu().to(torch.int16).contiguous(),
                  mimi_codes=codes.transpose(1, 2).cpu().to(torch.int16).contiguous(),
                  peer_codes=inputs.transpose(1, 2).cpu().to(torch.int16).contiguous())
    return arrays, native, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--voices", type=Path, default=VOICES)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if not (1 <= args.count <= 5 and 0 <= args.start <= len(SCENARIOS) - args.count and 50 <= args.steps <= 375):
        parser.error("Select 1–5 pilot prompts and 50–375 shared speech rows")
    extractor = Extractor(DEFAULT_MODEL, DEFAULT_MIMI, args.device)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
    voice_hash = digest(args.voices)
    for scenario in range(args.start, args.start + args.count):
        name = f"synthetic-{scenario+1:03d}"
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        if (out/"selfplay.json").exists():
            raise FileExistsError(f"{name} already exists")
        clock = timelines(args.steps*2)
        native_path = out/"native.safetensors"
        audio_path = out/"audio.npz"
        if native_path.exists():
            old, _, report = cached(native_path)
            if (old["source"]["id"] != name or old["source"]["frames"] != args.steps*2
                    or old["source"]["sha256"] != digest(audio_path) or old["voices_sha256"] != voice_hash):
                raise ValueError(f"{name}: unfinished audio does not match the requested run")
        else:
            arrays, native, report = generate(extractor, tokenizer, args.voices, scenario, args.steps, 1200+scenario)
            np.savez_compressed(audio_path, **arrays)
            report["audio_sha256"] = digest(audio_path)
        source = dict(id=name, records=[name+"/A", name+"/B"], frames=args.steps*2, sha256=report["audio_sha256"])
        common = dict(**extractor.identity, source=source, voices_sha256=voice_hash)
        if not native_path.exists():
            native_id = dict(common, text_policy="native emitted tokens",
                             prompt_policy="paired official voices and system text",
                             alignment="emitted audio, saved hidden states and cross-feed input on the 80 ms presentation grid")
            save_cache(native_path, native_id, native | clock, report)
        with np.load(audio_path, allow_pickle=False) as prepared, no_compile():
            features, feature_report = extractor.extract(prepared["audio"])
        save_cache(out/"features.safetensors", common, features | clock, feature_report)
        (out/"selfplay.json").write_text(json.dumps(report | {"phase4": feature_report}, indent=2)+"\n")
        print(name, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
