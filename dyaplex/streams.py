"""PersonaPlex input streams per participant (§4.1, App. D.1), computed once.

    python -m dyaplex build-streams --prepared P --mode real --device cuda    # Mimi + SentencePiece
    python -m dyaplex build-streams --prepared P --mode tiny                  # local stand-ins

Writes <P>/streams/<file_id>.npz:
  audio  int16 [8, F]   Mimi codes of the participant's 24 kHz audio at 12.5 Hz
  text   int32 [F]      dense inner monologue: subwords at word onsets, PAD/EPAD elsewhere [P D.1]
  voice  int16 [8, V]   ~10 s voice prompt (best own-speech window, -24 LUFS) [P D.1; A selection]
and <P>/streams/prompt.json (text-prompt token ids, mode, pins). Storage is ~200 bytes per second.
At training time the 17 streams for a role order are: text(agent), audio(agent), audio(partner).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import torch

from . import config as C
from . import speech as S
from .pcm_resample import CAUSAL_RESAMPLER, UPSTREAM_RESAMPLER, load_causal_audio
from .prepare import load_meta, split_pairs
from .face_data import atomic_write, audio_path, write_json
from speech_ai.artifacts import file_digest
from .vendor import (PERSONAPLEX_CHECKPOINT, PERSONAPLEX_TOKENIZERS, PINS, personaplex_tokenizer_files,
                     use_personaplex, verify)

PINNED_TOKENIZER_ASSETS = {name: {"bytes": size, "sha256": digest}
                           for name, (size, digest) in PERSONAPLEX_TOKENIZERS.items()}
FIXED_VOICE_FILE = 'voice-prompt.wav'
FIXED_VOICE_POLICY = 'external_presession'


class RealFrontend:
    """Mimi + tokenizer from the pinned PersonaPlex checkpoint (no 7B LM needed here)."""

    def __init__(self, device: str = "cuda", batch: bool = False, tokenizer_dir: Path | None = None,
                 upstream_resample: bool = False):
        import sentencepiece
        verify(("personaplex",))
        use_personaplex()
        from moshi.models import loaders
        from moshi.models.lm import _iterate_audio, encode_from_sphn, load_audio, normalize_audio
        from moshi.offline import wrap_with_system_tags
        assets = personaplex_tokenizer_files(tokenizer_dir)
        self.tokenizer_assets = PINNED_TOKENIZER_ASSETS
        self.mimi = loaders.get_mimi(assets[loaders.MIMI_NAME], device).eval().requires_grad_(False)
        self.tok = sentencepiece.SentencePieceProcessor(model_file=str(assets[loaders.TEXT_TOKENIZER_NAME]))
        self._iterate, self._encode, self._normalize = _iterate_audio, encode_from_sphn, normalize_audio
        self.load_pcm = load_audio if upstream_resample else load_causal_audio
        self.resampler = UPSTREAM_RESAMPLER if upstream_resample else CAUSAL_RESAMPLER
        self.text_prompt = [int(t) for t in self.tok.encode(wrap_with_system_tags(C.REFERENCE["speech"].text_prompt))]
        self.sr = int(self.mimi.sample_rate)
        self.frame = int(self.mimi.sample_rate / self.mimi.frame_rate)
        self.mode = "real"
        self.batch = batch
        self.device = device

    @torch.no_grad()
    def codes(self, wav: str, start_s: float = 0.0, seconds: float | None = None, normalize: bool = False) -> np.ndarray:
        audio = self.load_pcm(wav, self.sr)
        lo = int(start_s * self.sr)
        audio = audio[:, lo: None if seconds is None else lo + int(seconds * self.sr)]
        if normalize:
            audio = self._normalize(audio[0], self.sr, -24.0)[None]
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError(f'{wav}: empty or nonfinite PCM after preparation')
        if self.batch:
            n = -(-audio.shape[1] // self.frame) * self.frame          # pad to whole frames, as pad=True does
            x = np.zeros((1, 1, n), np.float32)
            x[0, 0, :audio.shape[1]] = np.asarray(audio[0], np.float32)
            return self.mimi.encode(torch.from_numpy(x).to(self.device))[0, :8].cpu().numpy().astype(np.int16)
        with self.mimi.streaming(1):      # fresh streaming state per file (reset_streaming outside it raises)
            frames = [c[0, :8].cpu().numpy() for c in self._encode(self.mimi, self._iterate(audio, self.frame, pad=True))]
        return np.concatenate(frames, axis=1).astype(np.int16)

    def tokenize(self, text: str) -> list[int]:
        return [int(t) for t in self.tok.encode(text)]


class TinyFrontend:
    """Stand-ins used by the local smoke tests (band-energy codes, hashed text ids)."""

    def __init__(self, seed: int = 0):
        self.cfg = C.TINY["speech"]
        rng = np.random.default_rng(seed)
        self.text_prompt = [int(t) for t in rng.integers(4, self.cfg.text_card, 12)]
        self.mode = "tiny-standin"

    def codes(self, wav: str, start_s: float = 0.0, seconds: float | None = None, normalize: bool = False) -> np.ndarray:
        from .data import read_wav
        audio, rate = read_wav(Path(wav))
        audio = audio[int(start_s * rate): None if seconds is None else int((start_s + seconds) * rate)]
        return S.standin_audio_codes(audio, rate, int(len(audio) / rate * C.TOKEN_HZ), self.cfg.card).astype(np.int16)

    def tokenize(self, text: str) -> list[int]:
        return [4 + (sum(map(ord, text)) * 31 + i) % (self.cfg.text_card - 4) for i in range(max(1, len(text) // 4))]


def build(prepared: Path, mode: str = "real", device: str = "cuda", shard: str = "0/1", log=print,
          mimi_batch: bool = False, tokenizer_dir: Path | None = None, pairs: list[str] | None = None,
          upstream_resample: bool = False) -> dict:
    """shard 'i/n': this process handles every n-th participant starting at i (run n in parallel)."""
    if mode != "real" and (mimi_batch or tokenizer_dir is not None or upstream_resample):
        raise ValueError("Mimi options require real mode")
    by_pair = {pair: (a, b) for split in ("train", "val", "test") for pair, a, b in split_pairs(prepared, split)}
    selected = set(by_pair if pairs is None else pairs)
    unknown = selected - by_pair.keys()
    if unknown:
        raise ValueError(f"Pairs absent from the prepared manifest: {sorted(unknown)}")
    ids = sorted({fid for pair in selected for fid in by_pair[pair]})
    i, n = map(int, shard.split("/"))
    if not 0 <= i < n:
        raise ValueError("invalid shard; expected 0 <= index < count")
    front = RealFrontend(device, mimi_batch, tokenizer_dir, upstream_resample) if mode == "real" else TinyFrontend()
    out = prepared / "streams"
    out.mkdir(exist_ok=True)
    info = {"schema": 2, "mode": front.mode, "mimi_batch": mimi_batch, "text_prompt": front.text_prompt,
            "pins": {k: v[1] for k, v in PINS.items()}, "checkpoint": list(PERSONAPLEX_CHECKPOINT),
            "participant_count": len({fid for pair in by_pair.values() for fid in pair}),
            "role": "audio-own/text-own/voice-own", "text_timing": "annotated-onset-causal-epad"}
    if mode == "real":
        info.update(tokenizer_assets=front.tokenizer_assets, audio_resampler=front.resampler,
                    frontend_device=torch.device(device).type)
    if (out / "prompt.json").exists() and prompt(prepared) != info:
        raise ValueError(f"Incompatible prompt metadata in {out}; use a fresh prepared view")
    done = 0
    for fid in ids[i::n]:
        target = out / f"{fid}.npz"
        meta = load_meta(prepared, fid)
        wav = audio_path(prepared, meta)
        digest = file_digest(wav)
        if "wav_sha256" in meta and digest != meta["wav_sha256"]:
            raise ValueError(f"{fid}: audio digest changed")
        header = _header(prepared, fid, digest, info)
        if target.exists():
            load(prepared, fid, expected=header)
            continue
        audio = front.codes(str(wav))
        text = S.inner_monologue([tuple(w) for w in meta["words"]], front.tokenize, audio.shape[1], causal_epad=True)
        voice = front.codes(str(wav), meta["voice_clip_start_s"], C.REFERENCE["speech"].voice_prompt_s, normalize=True)
        atomic_write(target, lambda f: np.savez(f, audio=audio, text=text.astype(np.int32), voice=voice,
                                               provenance=np.array(json.dumps(header))))
        load(prepared, fid, expected=header)
        done += 1
        log(f"  built {fid}: {audio.shape[1]} audio frames, {voice.shape[1]} voice frames")
    write_json(out / "prompt.json", info)
    return {**{k: v for k, v in info.items() if k != "text_prompt"}, "built": done}


def load(prepared: Path, file_id: str, expected=None) -> dict:
    with np.load(prepared / "streams" / f"{file_id}.npz", allow_pickle=False) as z:
        stream = {k: z[k] for k in z.files}
    if expected is not None:
        if "provenance" not in stream or json.loads(str(stream["provenance"])) != expected:
            raise ValueError(f"{file_id}: stream cache provenance mismatch; use a fresh prepared view")
        for key in ("audio", "text", "voice"):
            x = stream[key]
            limit = (32000 if expected["mode"] == "real" else C.TINY["speech"].text_card) if key == "text" else 2048
            if x.dtype.kind not in "iu" or not x.size or x.min() < 0 or x.max() >= limit:
                raise ValueError(f"{file_id}: invalid {key} dtype or token range")
        a, t, v = (stream[k] for k in ("audio", "text", "voice"))
        if a.ndim != 2 or a.shape[0] != 8 or t.shape != (a.shape[1],) or v.ndim != 2 or v.shape[0] != 8:
            raise ValueError(f"{file_id}: invalid stream shape")
        meta = load_meta(prepared, file_id)
        if abs(a.shape[1] - meta["tokens"]) > 1 or v.shape[1] > 125:
            raise ValueError(f"{file_id}: audio/voice frame count disagrees with motion or prompt duration")
        voice_prompt = expected.get("voice_prompt")
        if voice_prompt is not None and (v.shape[1] != voice_prompt["frames"]
                                         or voice_code_digest(v) != voice_prompt["codes_sha256"]):
            raise ValueError(f"{file_id}: voice codes differ from the pre-session prompt")
    return stream


def _header(prepared, file_id, digest, info):
    fields = ("mode", "mimi_batch", "checkpoint", "role", "text_timing", "tokenizer_assets", "audio_resampler",
              "frontend_device", "voice_prompt")
    return {
        "source_audio_sha256": digest,
        "source_meta_sha256": file_digest(prepared / "meta" / f"{file_id}.json"),
        **{k: info[k] for k in fields if k in info},
        "prompt": info["text_prompt"],
    }


def validated_load(prepared, file_id):
    meta = load_meta(prepared, file_id)
    digest = meta.get("wav_sha256") or file_digest(audio_path(prepared, meta))
    return load(prepared, file_id, _header(prepared, file_id, digest, prompt(prepared)))


def prompt(prepared: Path) -> dict:
    return json.loads((prepared / "streams" / "prompt.json").read_text())


def require_causal_frontend(info):
    if (info.get("audio_resampler") != CAUSAL_RESAMPLER or info.get("mimi_batch")
            or info.get("tokenizer_assets") != PINNED_TOKENIZER_ASSETS):
        raise ValueError("The real face pilot needs verified tokenizers, incremental Mimi and causal PCM resampling")


def voice_code_digest(codes):
    return hashlib.sha256(np.ascontiguousarray(codes, dtype='<i2').tobytes()).hexdigest()


def validate_voice_wav(path):
    """Use native-rate mono PCM so the streaming and replay loaders share the same prompt audio."""
    with wave.open(str(path), 'rb') as wav:
        actual = (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes())
    expected = (24000, 1, 2, round(24000 * C.REFERENCE['speech'].voice_prompt_s))
    if actual != expected:
        raise ValueError(f'{path}: expected a 10 s, 24 kHz mono PCM16 voice prompt')


def require_fixed_voice(prepared, info):
    voice = info.get('voice_prompt', {})
    if voice.get('policy') != FIXED_VOICE_POLICY or voice.get('frames') != 125:
        raise ValueError('The speech-conditioned face pilot needs a fixed pre-session voice; use python -m dyaplex.voice_prompt')
    path = prepared / 'streams' / FIXED_VOICE_FILE
    validate_voice_wav(path)
    if file_digest(path) != voice.get('wav_sha256'):
        raise ValueError('Pre-session voice WAV differs from the stream metadata')
    return path
