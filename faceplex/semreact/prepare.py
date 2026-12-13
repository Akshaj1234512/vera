"""Synthesize scheduled speech, paired UniLS motion and cached SemReact features."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from zlib import crc32

import numpy as np
from scipy.signal import resample_poly
import torch

from .dialogues import ROOT
from .gestures import FPS, compose, persona, schedule, speech_flags
from ..speech_features.extract import DATA, DEFAULT_MIMI, DEFAULT_MODEL, Extractor, digest, save_cache, timelines


KOKORO = DATA/"models/kokoro"
KOKORO_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
TTS_RATE = 24000
MAX_SAMPLES = (45*TTS_RATE//1920)*1920


def role_index(speaker):
    return 0 if speaker == "agent" else 1


def pad_audio(audio, samples):
    return np.pad(audio, ((0, 0), (0, samples-audio.shape[-1])))


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2)+"\n")


def voices_for_dialogue(root, rng):
    voices = sorted(p for p in (root/"voices").glob("*.pt") if p.stem[:2] in ("af", "am", "bf", "bm"))
    if len(voices) != 28:
        raise ValueError("Provide the 28 English Kokoro voice packs")
    packs, meta = [], []
    pool = list(voices)
    for _ in range(2):
        count = int(rng.integers(2, 4)) if rng.random() < .7 else 1
        chosen = rng.choice(pool, count, replace=False).tolist()
        pool = [x for x in pool if x not in chosen]
        weights = rng.dirichlet(np.full(count, 1.5))
        arrays = torch.stack([torch.load(v, map_location="cpu", weights_only=True) for v in chosen])
        weights = weights.astype(np.float32)
        pack = torch.einsum("v,v...->...", torch.from_numpy(weights), arrays)
        accent = chosen[int(weights.argmax())].stem[0]
        packs.append(pack)
        meta.append(dict(voices=[v.stem for v in chosen], weights=weights.tolist(), language=accent,
                         speed=float(rng.uniform(.9, 1.1))))
    return packs, meta


def load_kokoro(root):
    from kokoro import KModel, KPipeline
    import spacy

    if not spacy.util.is_package("en_core_web_sm"):
        raise RuntimeError("Install the small spaCy English model in the Kokoro environment first")
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(root/"config.json"),
                   model=str(root/"kokoro-v1_0.pth")).eval().requires_grad_(False)
    return {k: KPipeline(k, repo_id="hexgrad/Kokoro-82M", model=model, device="cpu") for k in ("a", "b")}


@torch.inference_mode()
def audio_for(folder, pipes):
    script = read_json(folder/"dialogue.json")
    path = folder/"audio.npz"
    if path.exists():
        raise FileExistsError(path)
    started = perf_counter()
    seed = crc32(script["id"].encode())
    rng = np.random.default_rng(seed)
    packs, voices = voices_for_dialogue(KOKORO, rng)
    pcm = np.zeros((2, MAX_SAMPLES), dtype=np.float32)
    pos = round(rng.uniform(.2, .5)*TTS_RATE)
    final = round(rng.uniform(.4, .9)*TTS_RATE)
    placed = []
    first_of_turn = pos
    dialogue = script["sentences"]
    for i, s in enumerate(dialogue):
        if not i or s["turn"] != dialogue[i-1]["turn"]:
            first_of_turn = pos
        role = role_index(s["speaker"])
        voice = voices[role]
        items = [x.audio.numpy().reshape(-1) for x in pipes[voice["language"]](
            s["text"], voice=packs[role], speed=voice["speed"]) if x.audio is not None]
        if not items:
            raise ValueError(f"Kokoro did not speak sentence {i} in {folder}")
        sentence = np.concatenate(items)
        end = pos + len(sentence)
        if end + final > MAX_SAMPLES:
            # Drop a partial turn rather than cutting within an utterance.
            placed = [previous for previous in placed if previous["turn"] != s["turn"]]
            pcm[:, first_of_turn:] = 0
            break
        pcm[role, pos:end] = sentence
        placed.append(dict(s, start_24k=pos, end_24k=end))
        if i + 1 < len(dialogue):
            following = dialogue[i+1]
            pause = ((.18, .55) if following["turn"] != s["turn"]
                     else ((.45, .9) if s["text"].endswith("?") else (.2, .6)))
            pos = end + round(rng.uniform(*pause)*TTS_RATE)
    if len({s["turn"] for s in placed}) < 3 or placed[-1]["end_24k"] < 6*TTS_RATE:
        raise ValueError(f"{folder} has insufficient dialogue after turn-boundary trimming")
    limit = placed[-1]["end_24k"] + final
    style = persona(np.random.default_rng(seed))
    plans = [schedule(placed, np.random.default_rng(seed+v+1), style) for v in range(2)]
    tail = max([e["end_s"] for variant in plans for e in variant] + [0.])
    used = min(MAX_SAMPLES, ((max(limit, round(tail*TTS_RATE)+1920) + 1919)//1920)*1920)
    pcm = pcm[:, :used].copy()
    peak = np.max(np.abs(pcm), axis=1, keepdims=True)
    if (peak <= 0).any() or not np.isfinite(pcm).all() or (np.count_nonzero(pcm, axis=0) > 1).any():
        raise ValueError("Kokoro tracks must be finite, distinct and alternating")
    pcm *= .95/peak
    # Resample each scheduled utterance separately so FIR tails stay on its own channel.
    audio = np.zeros((2, used*2//3), dtype=np.float32)
    for s in placed:
        a, b = s["start_24k"], s["end_24k"]
        r = role_index(s["speaker"])
        start, end = round(2*a/3), round(2*b/3)
        audio[r, start:end] = resample_poly(pcm[r, a:b], 2, 3)[:end-start]
    np.clip(audio, -1., 1., out=audio)
    frames = used//960
    np.savez_compressed(path, audio=audio, audio_24k=pcm, audio_rate=16000, motion_fps=FPS,
                        motion_time_s=np.arange(frames)/FPS, own_speech=speech_flags(placed, frames))
    report = dict(id=script["id"], split=script["split"], audio_sha256=digest(path),
                  turns=len({s["turn"] for s in placed}), sentences=placed, voices=voices,
                  seed=seed, seed_policy="CRC32 of identifier for audio and persona",
                  persona=style, events=plans, seconds=used/24000, frames=frames,
                  added_tail_s=max(0., (used-limit)/24000), kokoro_revision=KOKORO_REVISION,
                  synthesis_seconds=perf_counter()-started)
    write_json(folder/"timing.json", report)
    print(folder.name, "Kokoro", frames, "frames", report["synthesis_seconds"], flush=True)


@torch.inference_mode()
def motion_for(folder, teacher, device):
    meta = read_json(folder/"timing.json")
    if (folder/"motion.npz").exists():
        raise FileExistsError(folder/"motion.npz")
    with np.load(folder/"audio.npz", allow_pickle=False) as a:
        audio, own, grid = a["audio"], a["own_speech"], a["motion_time_s"]
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    base = []
    for r in (0, 1):
        torch.manual_seed(meta["seed"]+r)
        pcm = torch.from_numpy(audio[[r, 1-r]]).to(device)[None]
        base.append(teacher.inference(audio=pcm, tau=1., cfg=1.5)["pred_motion_code"][0].cpu().numpy())
    base = np.stack(base).astype(np.float32)
    if base.shape != (2, meta["frames"], 108) or not np.isfinite(base).all():
        raise ValueError("UniLS did not preserve the paired 25 Hz grid")
    variants = [compose(base[0], own[0], meta["sentences"], events) for events in meta["events"]]
    composed = np.stack([np.stack([v["motion"], base[1]]) for v in variants])
    named = {key: np.stack([v[key] for v in variants]) for key in variants[0] if key != "motion"}
    np.savez_compressed(folder/"motion.npz", base=base, motion=composed, motion_time_s=grid,
                        motion_valid=np.zeros_like(composed, dtype=bool), **named)
    report = dict(id=meta["id"], split=meta["split"], events=meta["events"], variants=2,
                  motion_sha256=digest(folder/"motion.npz"), audio_sha256=digest(folder/"audio.npz"),
                  motion_seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated(device))
    write_json(folder/"motion.json", report)
    print(folder.name, "UniLS and gestures", report["motion_seconds"], flush=True)


def features_for(folder, extraction):
    from moshi.utils.compile import no_compile

    meta = read_json(folder/"timing.json")
    audio_path = folder/"audio.npz"
    with np.load(audio_path, allow_pickle=False) as a, no_compile():
        extracted, report = extraction.extract(a["audio"])
    source = dict(id=meta["id"], split=meta["split"], frames=meta["frames"],
                  records=[meta["id"]+"/agent", meta["id"]+"/user"], sha256=digest(audio_path))
    identity = dict(extraction.identity, source=source, data_quality=dict(lip_sync_supervision="blocked",
                                                                        gesture_source="verified analytic"))
    save_cache(folder/"features.safetensors", identity, extracted | timelines(meta["frames"]), report)
    write_json(folder/"features.json", report)
    print(folder.name, "PersonaPlex features", report["mimi_s"]+report["temporal_s"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audio", "motion", "features"))
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    folders = [args.out/name for name in args.ids]
    if args.stage == "audio":
        pipes = load_kokoro(KOKORO)
        for folder in folders:
            audio_for(folder, pipes)
    elif args.stage == "motion":
        from ..data_quality.unils_probe import load

        dev = torch.device(args.device)
        teacher = load(DATA/"models/unils", dev)
        for folder in folders:
            motion_for(folder, teacher, dev)
    else:
        extractor = Extractor(DEFAULT_MODEL, DEFAULT_MIMI, args.device)
        for folder in folders:
            features_for(folder, extractor)


if __name__ == "__main__":
    main()
