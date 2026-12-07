"""Trained DyaPlex -> Samhita's rig (agent-only streaming, §4.4) for one recorded pair.

    python -m dyaplex infer --prepared P --tokens P/tokens --codecs runs/codecs \
        --tower runs/tower-face/tower_030000.pt --pair <pair key> --agent <file_id> --start-s 30 --seconds 20 \
        --out runs/demo

Replays a recorded conversation causally: PersonaPlex states from both speakers' audio, the partner's
observed motion tokens in the [A] slots, the agent's tokens sampled frame by frame (τ = 1.0, top-k 200),
decoded by the causal part decoders, mapped to the 21 human channels and driven onto the 27-actuator
rig with the existing speech_ai replay (video with the agent's audio).
Use a face-variant checkpoint (--variant face): the body-only model never trains the face codes.
Live use (microphone + camera partner motion) needs PersonaPlex's streaming loop (LMGen) and an online
body/face tracker for the partner; Session.step_frame is the per-frame entry point for that loop.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from . import config as C
from . import rig
from . import layout
from .face_data import FAU, audio_path
from speech_ai.artifacts import file_digest
from . import streams as ST
from .codec import decode_all
from .codec_train import load_codecs
from .generate import Session
from .prepare import load_meta, load_norm, load_valid, split_pairs
from .tower import MotionTower
from .tower_data import PairData, SpeechTower
from .train_tower import speech_lm


def face_partner_indices(valid, start, end, mode="matched", delay_ticks=0):
    """Return source token indices for aligned and delayed face inputs on identical support."""
    if not 0 <= start <= end <= len(valid):
        raise ValueError("The partner window must lie within the recorded face-validity grid")
    if (mode not in ("matched", "absent", "delayed") or delay_ticks < 0
            or mode == "delayed" and delay_ticks == 0 or mode == "absent" and delay_ticks):
        raise ValueError("Expected a positive delay for delayed partner motion, or nonnegative matched support delay")
    positions = np.arange(start, end)
    if mode == "absent":
        return np.full(len(positions), -1, dtype=np.int64)
    shifted = positions - delay_ticks
    shared = valid[positions] & (shifted >= 0) & valid[np.maximum(shifted, 0)]
    return np.where(shared, shifted if mode == "delayed" else positions, -1)


class RecordedRollout:
    """One loaded checkpoint for causally conditioned recorded-audio rollouts."""

    def __init__(self, prepared, tokens, codecs_dir, tower_ckpt, config, device, speech_cache=None):
        self.prepared = prepared
        self.config = config
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        ck = torch.load(tower_ckpt, map_location="cpu", weights_only=False)
        self.cfg = tcfg = C.TowerConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["tower"].items()})
        self.spec = layout.LAYOUTS[tcfg.motion_layout]
        self.compact = self.spec != layout.REFERENCE
        if self.compact and self.device.type == "cuda" and torch.cuda.device_count() != 1:
            raise ValueError("Compact CUDA replay requires one visible GPU")
        self.step, self.ablation = ck.get("step"), ck.get("ablation", "none")
        signature = ck.get("signature", {})
        if signature and config != signature["config"]:
            raise ValueError("Requested speech configuration does not match the checkpoint")
        if self.compact:
            self.token_meta = json.loads((tokens / "tokens.json").read_text())
            meta = self.token_meta
            if (meta["source"] != FAU or meta["codec_sha256"] != file_digest(codecs_dir / "face.pt")
                    or meta["norm_sha256"] != file_digest(prepared / "norm.npz")):
                raise ValueError("Face token, codec or normalizer provenance mismatch")
            if signature["artifacts"]["norm"] != meta["norm_sha256"] or signature["artifacts"]["codec"] != meta["codec_sha256"]:
                raise ValueError("Face checkpoint uses a different codec or normalization")
            if meta["layout"] != tcfg.motion_layout:
                raise ValueError("Motion tokens and checkpoint use different layouts")
            if "head" in self.spec.parts and (meta.get("head_codec_sha256") != file_digest(codecs_dir / "head.pt")
                                              or signature["artifacts"].get("head_codec") != meta["head_codec_sha256"]):
                raise ValueError("Head codec provenance mismatch")
        self.model = MotionTower(tcfg)
        if self.ablation != "none":
            self.model.ablate(self.ablation)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        scfg = C.SpeechConfig(**signature["speech"]) if signature else C.CONFIGS[config]["speech"]
        self.context = signature.get("context") if self.compact else None
        prompt = ST.prompt(prepared)
        self.voice_prompt = prompt.get("voice_prompt")
        if config == 'face-pilot':
            ST.require_causal_frontend(prompt)
            if self.model.requires_speech:
                ST.require_fixed_voice(prepared, prompt)
        if speech_cache is None:
            lm = speech_lm(config, self.device) if self.model.requires_speech else None
            self.speech = SpeechTower(lm, scfg, prompt["text_prompt"], tcfg.speech_layers)
            self.speech_cache_sha = None
            self.speech_source = "online_teacher_forced" if lm is not None else "disabled_by_ablation"
        else:
            if not self.compact:
                raise ValueError("The speech-state cache supports compact face layouts only")
            from .speech_cache import CachedSpeechTower

            self.speech = CachedSpeechTower(speech_cache, prepared, config, scfg, self.context)
            self.speech_cache_sha = file_digest(speech_cache / "index.json")
            self.speech_source = "cached_teacher_forced" if self.model.requires_speech else "disabled_by_ablation"
        self.data = PairData.__new__(PairData)
        self.data.prepared, self.data.tokens_dir, self.data.spec = prepared, tokens, self.spec
        self.norm = load_norm(prepared)
        self.codecs = load_codecs(codecs_dir, "cpu", self.spec.parts if self.compact else C.PARTS)
        self.pairs = {key: (a, b) for split in ("train", "val", "test") for key, a, b in split_pairs(prepared, split)}

    def _states(self, agent, user, start, end, role):
        if self.context is None:
            return self.speech.states(agent, user, start, end, role=role)
        chunk = min(self.context, self.speech.context - self.speech.prompt_frames(agent["voice"]))
        if chunk < 1:
            raise ValueError("Speech prefix exhausts the configured context")
        # Use the same absolute clip chunks as training, including the left-side history
        # of the first intersecting chunk. Every invocation stops at the requested end.
        blocks = []
        for left in range(start // chunk * chunk, end, chunk):
            states = self.speech.states(agent, user, left, min(end, left + chunk), role=role)
            blocks.append(states[:, max(0, start - left):].cpu())
        return torch.cat(blocks, dim=1)

    @torch.no_grad()
    def predict(self, pair, agent, first, end, *, seed=0, top_k=200, partner_mode="matched", partner_delay_ticks=0,
                exact=False):
        ids = self.pairs.get(pair, ())
        if agent not in ids or len(ids) != 2:
            raise ValueError(f"{pair}: expected two prepared participants including {agent}")
        if not 0 <= first < end:
            raise ValueError("Expected a nonnegative start and at least one motion frame")
        if not self.compact and (partner_mode != "matched" or partner_delay_ticks):
            raise ValueError("Partner-motion controls require the compact face layout")
        user = next(i for i in ids if i != agent)
        # Motion token and speech caches are both indexed at 12.5 Hz.
        a, b = self.data._streams(user), self.data._streams(agent)
        partner = self.data._tokens(user)
        if self.compact:
            record = self.token_meta["participants"][user]
            if file_digest(self.data.tokens_dir / f"{user}.npy") != record["sha256"]:
                raise ValueError(f"Partner tokens differ from their manifest for {user}")
        available = min(len(partner), a["audio"].shape[1], b["audio"].shape[1])
        if exact and end > available:
            raise ValueError(f"{pair}: held-out window ends at token {end}, only {available} are available")
        end = min(end, available)
        if end <= first:
            raise ValueError("Requested clip is outside the available inputs")
        start = max(0, first - self.cfg.window_tokens // self.spec.step) if self.compact else 0
        indices = np.arange(start, end)
        if self.compact:
            v = load_valid(self.prepared, user)
            track_valid = layout.frame_valid(self.spec, v["body"][:2 * end].reshape(-1, 2).all(1),
                                             v["face"][:2 * end].reshape(-1, 2).all(1))
            indices = face_partner_indices(track_valid, start, end, partner_mode, partner_delay_ticks)
        valid = indices >= 0
        partner = partner[np.maximum(indices, 0)]
        t0 = time.perf_counter()
        states = self._states(b, a, start, end, (user, agent)) if self.model.requires_speech else []
        if self.model.requires_speech and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        speech_s = time.perf_counter() - t0 if self.model.requires_speech else None
        session = Session(self.model, [h[None] for h in states], C.SampleConfig(temperature=1.0, top_k=top_k), seed)
        t0 = time.perf_counter()
        sampled = np.stack([session.step_frame(row if ok else None, partner_missing=not ok)[1]
                            for row, ok in zip(partner, valid)])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        tower_s = time.perf_counter() - t0
        offset = first - start
        if self.compact:
            cols = np.cumsum([0] + [C.PART_QUANTIZERS[p] for p in self.spec.parts])
            decoded = {p: self.codecs[p].decode(torch.tensor(sampled[None, :, cols[i]:cols[i + 1]] - C.PART_BAND[p]))[0]
                       .numpy()[2 * offset:] for i, p in enumerate(self.spec.parts)}
            human, fields = rig.face_human_channels(decoded["face"], self.norm["face"], FAU)
            if "head" in decoded:
                head, head_fields = rig.head_channels(decoded["head"], self.norm["head"])
                n = min(len(head), len(human))
                human, head = human[:n], head[:n]
                human[:, :5] = rig.smooth_head(head)     # head yaw/pitch/roll + gaze yaw/pitch, causal low-pass
                fields.update(head_fields)
            fields["partner_source_token_index"] = indices[offset:]
        else:
            parts = decode_all(self.codecs, sampled)
            human, fields = rig.human_channels({key: value[2 * offset:] for key, value in parts.items()}, self.norm)
        report = {"pair": pair, "agent": agent, "partner": user, "start_s": first / C.TOKEN_HZ,
                  "seconds": (end - first) / C.TOKEN_HZ, "layout": self.cfg.motion_layout,
                  "ablation": self.ablation, "speech_mode": self.config, "partner_mode": partner_mode,
                  "partner_delay_ticks": partner_delay_ticks,
                  "input_mode": "recorded_teacher_forced_speech" if self.model.requires_speech else "recorded_motion_only",
                  "speech_s": speech_s, "speech_source": self.speech_source, "seed": seed, "top_k": top_k,
                  "speech_cache_sha256": self.speech_cache_sha,
                  "speech_state_offset": self.speech.cfg.state_offset,
                  "speech_context_frames": self.context, "tower_ms_per_frame": 1000 * tower_s / len(partner)}
        if self.model.requires_speech:
            report["voice_prompt"] = self.voice_prompt
        if self.compact and "head" in self.spec.parts:
            report["head_smoothing_s"] = {"head": rig.HEAD_SMOOTH_S, "gaze": rig.GAZE_SMOOTH_S}
        return human, sampled[offset:], valid[offset:], fields, report


def run(prepared: Path, tokens: Path, codecs_dir: Path, tower_ckpt: Path, pair: str, agent: str, out: Path,
        start_s: float = 0.0, seconds: float = 20.0, config: str = "reference", top_k: int | None = 200,
        seed: int = 0, device: str = "auto", video: bool = True, speech_cache=None,
        partner_mode="matched", partner_delay_ticks=0) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rollout = RecordedRollout(prepared, tokens, codecs_dir, tower_ckpt, config, device, speech_cache=speech_cache)
    f0, frames = int(start_s * C.TOKEN_HZ), int(seconds * C.TOKEN_HZ)
    human, codes, valid, fields, report = rollout.predict(pair, agent, f0, f0 + frames, seed=seed, top_k=top_k,
                                                         partner_mode=partner_mode, partner_delay_ticks=partner_delay_ticks)
    if rollout.compact:
        np.savez_compressed(out / "face.npz", time_s=np.arange(len(human)) / C.MOTION_FPS,
                            partner_valid=valid, codes=codes, face_source=FAU, **fields)
    source = "dyaplex_face_fixture_random_speech" if config == "face-fixture" else rig.SOURCE_TRAINED
    if not rollout.model.requires_speech:
        source = "dyaplex_speech_blind_checkpoint"
    teacher = rig.write_teacher(out / "teacher_dyaplex.npz", human, source=source, causal_codec=rollout.compact)
    physical_start, duration = report["start_s"], report["seconds"]
    user = report["partner"]
    partner_wav = rig.crop_wav(audio_path(prepared, load_meta(prepared, user)), out / "partner.wav", physical_start, duration)
    agent_wav = rig.crop_wav(audio_path(prepared, load_meta(prepared, agent)), out / "agent.wav", physical_start, duration)
    sim = rig.drive_rig(teacher, partner_wav, agent_wav, out / "rig", video,
                        title=f"DyaPlex {config} step {rollout.step} → VERA face")
    report.update(tower=str(tower_ckpt), simulation=sim["replay"])
    if video:
        report["video"] = str(out / "rig" / "rig.mp4")
    (out / "infer.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
