"""Cache frozen PersonaPlex temporal states from prepared, prerecorded UniLS-Talk pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import scipy
from scipy.signal import firwin, upfirdn
import torch

from ..real_motion.manifest import DATASET, FPS, REVISION, load_manifest, pair_info, record_info
from ..real_motion.prepare import AUDIO_RATE, CHANNELS, SAMPLES_PER_FRAME


DATA = Path("data/faceplex")
PILOT = Path(__file__).resolve().parents[1] / "real_motion/pilot.json"
MODEL_REPO = "nvidia/personaplex-7b-v1"
MODEL_REVISION = "fdaf4090a61cb315c138a1faee287ffd6c716309"
CODE_REVISION = "3428dfd95309a7f3c84fd93259ded0f810d1ff91"
DEFAULT_MODEL = Path(".cache/vera/hf/hub/models--nvidia--personaplex-7b-v1") / (
    f"snapshots/{MODEL_REVISION}/model.safetensors"
)
DEFAULT_MIMI = Path("data/models/personaplex-tokenizers/tokenizer-e351c8d8-checkpoint125.safetensors")
MODEL_SHA256 = "db1290db583cdaa6cb4de444ed279e0b586ca2a372b41434b07a7461c8c0e2f4"
MIMI_SHA256 = "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50"
SPEECH_FPS = 12.5
CODEC_RATE = 24000
CODEC_FRAME = 1920
WIDTH = 4096
DELAYS = (0, 0, *([1] * 7), 0, *([1] * 7))
TEXT_PAD = 3
ROLES = ((0, 1), (1, 0))
SCHEMA = 1


def digest(path):
    fingerprint = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def read_sample(path, item):
    """Validate against the frozen manifest, retaining Phase 2 assignment and time grid."""
    conversation, _, start = pair_info(item)
    samples, frames = item["frames"] * SAMPLES_PER_FRAME, item["frames"]
    with np.load(path, allow_pickle=False) as data:
        audio, motion, speaking = data["audio"], data["motion"], data["speaking"]
        times = data["motion_time_s"]
        roles_match = (data["record_keys"].tolist() == item["records"] and data["split"].item() == item["split"])
        rates_match = (data["audio_rate"].item() == AUDIO_RATE and data["motion_fps"].item() == FPS)
        if (not roles_match or not rates_match or data["source_start_s"].item() != start
                or data["channels"].tolist() != CHANNELS or audio.shape != (2, samples)
                or motion.shape != (2, frames, len(CHANNELS)) or speaking.shape != (2, frames)
                or speaking.dtype != bool or audio.dtype != np.float32 or motion.dtype != np.float32
                or not np.array_equal(times, np.arange(frames) / FPS)
                or not np.isfinite(audio).all() or not np.isfinite(motion).all() or (np.abs(audio) > 1).any()):
            raise ValueError(f"{path}: invalid Phase 2 layout, timeline, or speaker assignment")
        reactions = data["reaction_labels"] if "reaction_labels" in data else None
        if reactions is not None and (reactions.shape != (2, frames) or reactions.dtype.kind not in "biu"):
            raise ValueError(f"{path}: reaction_labels must have two aligned integer tracks")
    return dict(audio=audio, motion=motion, speaking=speaking, reaction_labels=reactions,
                conversation=conversation, start=start)


def causal_resample(audio):
    """Reuse the VERA DyaPlex causal FIR policy for the fixed 16 to 24 kHz conversion."""
    taps = (3 * firwin(61, 1 / 3, window=("kaiser", 5))).astype(np.float32)
    n = audio.shape[-1] * 3 // 2
    return upfirdn(taps, audio, up=3, down=2, axis=-1)[..., :n]


def timelines(frames):
    """Pair consecutive 25 Hz motion frames and mark an optional repeated tail."""
    count = (frames + 1) // 2
    indices = np.arange(2 * count).reshape(count, 2)
    target_time = np.arange(count, dtype=np.float64) / SPEECH_FPS
    return dict(target_time_s=torch.from_numpy(target_time),
                audio_token_end_s=torch.from_numpy((np.arange(count) + 1) / SPEECH_FPS),
                motion_time_s=torch.from_numpy(indices / FPS),
                motion_index=torch.from_numpy(np.minimum(indices, frames - 1)),
                motion_valid=torch.from_numpy(indices < frames))


def model_input(lm, codes):
    """Match upstream forward_train: delay each codebook, prepend BOS, take T inputs."""
    from moshi.models.lm import _delay_sequence

    start = lm._get_initial_token().expand(codes.shape[0], -1, -1)
    return torch.cat((start, _delay_sequence(list(lm.delays), codes, start)), dim=2)[..., :-1].contiguous()


def flags(item):
    keys = [record_info(key)[1] for key in item["records"]]
    notes = {"absolute_audio_face_sync": "unverified", "lip_sync_supervision": "blocked"}
    if set(keys) == {"P0049", "P0050"}:
        notes["quiet_pair"] = True
    if "P0049" in keys:
        notes["P0049"] = "possible partner-audio bleed during silence; exclude from positive speaking supervision"
    if "P1125" in keys:
        notes["P1125"] = "gaze excursion at 14.64–14.68 s and unresolved blink fit near 14.83–14.90 s; exclude affected gaze supervision"
    return notes


class Extractor:
    def __init__(self, weights, codec, device):
        from moshi.models import loaders

        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The pretrained pilot expects one selected CUDA device")
        torch.cuda.set_device(self.device)
        repo = Path(loaders.__file__).resolve().parents[3]
        revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "--", "moshi"], text=True)
        if (revision != CODE_REVISION or dirty):
            raise ValueError(f"Expected clean pinned NVIDIA PersonaPlex source at {CODE_REVISION}, got {revision}")
        for path, expected in ((weights, MODEL_SHA256), (codec, MIMI_SHA256)):
            if digest(path) != expected:
                raise ValueError(f"{path}: file does not match the pinned PersonaPlex release")

        self.identity = dict(schema=SCHEMA, model=MODEL_REPO, model_revision=MODEL_REVISION,
                             model_sha256=MODEL_SHA256, mimi_sha256=MIMI_SHA256, nvidia_code_revision=revision,
                             torch_version=str(torch.__version__), scipy_version=scipy.__version__,
                             dtype="bfloat16", feature="32-layer causal temporal transformer after final out_norm",
                             roles=[list(role) for role in ROLES], delays=list(DELAYS), text_pad=TEXT_PAD,
                             text_policy="constant native text padding", prompt_policy="fresh BOS, no prompt",
                             alignment="output position p maps to motion frames 2p and 2p+1",
                             speech_fps=SPEECH_FPS, motion_fps=FPS, source_audio_rate=AUDIO_RATE,
                             codec_rate=CODEC_RATE, resampler="causal Kaiser FIR 3/2, 61 taps, 0.625 ms group delay",
                             mimi_policy="reset per conversation; one causal 1920-sample input per token row",
                             odd_tail="zero-pad PCM, repeat only last motion frame, mark it invalid")

        torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        self.lm = loaders.get_moshi_lm(weights, device=self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.mimi = loaders.get_mimi(codec, device=self.device).eval().requires_grad_(False)
        torch.cuda.synchronize(self.device)
        if (self.lm.dim != WIDTH or len(self.lm.transformer.layers) != 32 or self.lm.num_codebooks != 17
                or self.lm.text_padding_token_id != TEXT_PAD or tuple(self.lm.delays) != DELAYS
                or (self.mimi.sample_rate, self.mimi.frame_rate, self.mimi.num_codebooks) != (CODEC_RATE, SPEECH_FPS, 8)
                or any(p.is_meta or p.requires_grad for model in (self.lm, self.mimi) for p in model.parameters())):
            raise RuntimeError("Unexpected frozen PersonaPlex or Mimi architecture")
        self.load_report = dict(gpu=torch.cuda.get_device_name(self.device), model_load_s=perf_counter()-start,
                                load_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                                load_peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device),
                                persona_parameters=sum(p.numel() for p in self.lm.parameters()))
        print(json.dumps(self.load_report), flush=True)

    @torch.inference_mode()
    def audio_codes(self, audio):
        pcm = causal_resample(audio)
        # Preserve decoded amplitude. The resampling FIR can slightly overshoot full scale.
        np.clip(pcm, -1., 1., out=pcm)
        pcm = np.pad(pcm, ((0, 0), (0, -pcm.shape[-1] % CODEC_FRAME)))
        signal = torch.from_numpy(pcm).to(self.device)[:, None]
        with self.mimi.streaming(2):
            chunks = [self.mimi.encode(frame.contiguous()) for frame in signal.split(CODEC_FRAME, dim=-1)]
        if any(chunk.shape != (2, 8, 1) for chunk in chunks):
            raise RuntimeError("Mimi did not emit one code row per 80 ms PCM block")
        codes = torch.cat(chunks, dim=-1)
        if not bool(((0 <= codes) & (codes < self.mimi.cardinality)).all()):
            raise RuntimeError("Mimi returned an out-of-range token")
        return codes

    @torch.inference_mode()
    def hidden_states(self, audio_codes):
        ordered = torch.stack([torch.cat((audio_codes[self_id], audio_codes[user_id]))
                               for self_id, user_id in ROLES])
        text = torch.full_like(ordered[:, :1], TEXT_PAD)
        tokens = model_input(self.lm, torch.cat((text, ordered), dim=1))
        embedded = self.lm.embed_codes(tokens)
        hidden = self.lm.out_norm(self.lm.transformer(embedded))
        shape = (2, audio_codes.shape[-1], WIDTH)
        if (hidden.shape != shape or hidden.dtype != torch.bfloat16 or not bool(torch.isfinite(hidden).all())):
            raise RuntimeError(f"Invalid pretrained temporal states, expected {shape} bfloat16")
        return hidden

    @torch.inference_mode()
    def extract(self, audio):
        from moshi.utils.compile import no_compile

        torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        # Keep codec eager so one pilot uses modest memory and no compile cache.
        with no_compile():
            codes = self.audio_codes(audio)
        torch.cuda.synchronize(self.device)
        middle = perf_counter()
        hidden = self.hidden_states(codes)
        torch.cuda.synchronize(self.device)
        report = dict(mimi_s=middle-start, temporal_s=perf_counter()-middle,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        # Clone CPU tensors outside inference-mode in downstream callers if training is eventually approved.
        return dict(hidden=hidden.cpu().contiguous(),
                    mimi_codes=codes.transpose(1, 2).to(device="cpu", dtype=torch.int16).contiguous()), report


def cached(path, expected_identity=None):
    with safe_open(path, framework="pt", device="cpu") as file:
        identity = json.loads(file.metadata()["identity"])
        if expected_identity is not None and identity != expected_identity:
            raise ValueError(f"{path}: incompatible cache identity; select a separate output directory")
        report = json.loads(file.metadata()["run"])
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    frame_count = identity["source"]["frames"]
    clock = timelines(frame_count)
    count = len(clock["target_time_s"])
    hidden, codes = tensors["hidden"], tensors["mimi_codes"]
    if (hidden.dtype != torch.bfloat16 or hidden.shape != (2, count, WIDTH)
            or not torch.isfinite(hidden).all() or codes.dtype != torch.int16 or codes.shape != (2, count, 8)
            or not ((0 <= codes) & (codes < 2048)).all()
            or any(tensors[key].dtype != value.dtype or not torch.equal(tensors[key], value)
                   for key, value in clock.items())):
        raise ValueError(f"{path}: invalid hidden states, Mimi codes, or clock")
    return identity, tensors, report


def save_cache(path, identity, tensors, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
    try:
        meta = {"identity": json.dumps(identity, sort_keys=True), "run": json.dumps(report, sort_keys=True)}
        save_file(tensors, temp, metadata=meta)
        # Install only once. A racing writer must have the same identity.
        try:
            path.hardlink_to(temp)
        except FileExistsError:
            cached(path, expected_identity=identity)
    finally:
        temp.unlink(missing_ok=True)


@torch.inference_mode()
def smoke_test(extractor, audio):
    """Check the real checkpoint on a short synchronized excerpt."""
    from moshi.models.lm import LMGen
    from moshi.utils.compile import no_compile

    ticks = min(25, audio.shape[-1] // (2 * SAMPLES_PER_FRAME))
    excerpt = audio[:, :ticks * 2 * SAMPLES_PER_FRAME].copy()
    if ticks < 6:
        raise ValueError("The smoke test needs at least six recorded 80 ms steps")
    pair, report = extractor.extract(excerpt)
    with no_compile():
        codes = extractor.audio_codes(excerpt)
        tick = 5
        changed = excerpt.copy()
        changed[0, tick * 2 * SAMPLES_PER_FRAME:] = 0
        altered_codes = extractor.audio_codes(changed)
        silence = extractor.audio_codes(np.zeros((2, 2 * SAMPLES_PER_FRAME), dtype=np.float32))
        short = extractor.audio_codes(excerpt[:, :SAMPLES_PER_FRAME].copy())
    torch.testing.assert_close(codes[:, :, :tick], altered_codes[:, :, :tick], atol=0, rtol=0)
    torch.testing.assert_close(codes[1], altered_codes[1], atol=0, rtol=0)
    if torch.equal(codes[0, :, tick:], altered_codes[0, :, tick:]):
        raise RuntimeError("Audio suffix probe did not perturb the self track")
    assert silence.shape == short.shape == (2, 8, 1)
    assert torch.equal(silence[0], silence[1]) and not timelines(1)["motion_valid"][0, 1]
    base = extractor.hidden_states(codes)
    swapped = extractor.hidden_states(codes.flip(0))
    changed_hidden = extractor.hidden_states(altered_codes)
    torch.testing.assert_close(base.flip(0), swapped, atol=.035, rtol=.015)
    torch.testing.assert_close(base[:, :tick + 1], changed_hidden[:, :tick + 1], atol=0, rtol=0)
    assert not torch.equal(base[:, 0], torch.zeros_like(base[:, 0]))
    assert not torch.equal(base[:, tick + 1:], changed_hidden[:, tick + 1:])

    # Compare inputs to the NVIDIA upstream streaming cache, with no depth or sampling pass.
    lm = extractor.lm
    raw = torch.cat((torch.full_like(codes[:1, :1, :6], TEXT_PAD), codes[:1, :, :6], codes[1:, :, :6]), dim=1)
    inputs = model_input(lm, raw)
    gen = LMGen(lm, device=extractor.device, sample_rate=CODEC_RATE, use_sampling=False)
    step_outputs = []
    with gen.streaming(1):
        # LMGen offset zero is reserved for BOS. Feeding real audio at that
        # offset overwrites its first semantic tokens with the initial token.
        assert gen.prepare_step_input() is None
        for t in range(raw.shape[-1]):
            frame = raw[..., t:t+1]
            placement = gen.prepare_step_input(frame[:, 9:], frame[:, 1:9], frame[:, 0, 0])
            upstream_input = placement[0]
            torch.testing.assert_close(upstream_input, inputs[..., t:t+1], atol=0, rtol=0)
            step_outputs.append(lm.forward_codes(upstream_input)[0])
            # The generation routine increments it after processing; all rows used here are already forced.
            gen._streaming_state.offset += 1
    official = lm.forward_codes(inputs)[0]
    difference = (torch.cat(step_outputs, dim=1).float() - official.float()).abs()
    torch.testing.assert_close(torch.cat(step_outputs, dim=1), official, atol=.20, rtol=.04)
    torch.testing.assert_close(base[:1, :6], official, atol=.20, rtol=.04)
    return dict(**report, seconds=ticks / SPEECH_FPS, shape=list(pair["hidden"].shape),
                codec_rows=ticks, role_swap_max_abs=float((base.flip(0).float()-swapped.float()).abs().max()),
                future_suffix_prefix_max_abs=float((base[:, :tick+1].float()-changed_hidden[:, :tick+1].float()).abs().max()),
                official_streaming_input_match=True, streaming_vs_batch_max_abs=float(difference.max()),
                streaming_vs_batch_mean_abs=float(difference.mean()))


def run(args):
    items = load_manifest(args.manifest)
    if args.sample:
        items = [item for item in items if item["id"] == args.sample]
    if not items:
        raise ValueError("No conversation selected in this manifest")
    args.out.mkdir(parents=True, exist_ok=True)
    extractor = Extractor(args.weights, args.mimi, args.device)
    if args.smoke:
        # Datasets stay unchanged. The smoke sample is the first two seconds of a selected real pair.
        item = next((item for item in items if item["split"] == "val"), items[0])
        path = args.prepared / item["split"] / (item["id"] + ".npz")
        smoke = smoke_test(extractor, read_sample(path, item)["audio"])
        (args.out / "smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
        print("Smoke", json.dumps(smoke), flush=True)

    rows = []
    for item in items:
        relative = Path(item["split"]) / (item["id"] + ".npz")
        source = args.prepared / relative
        prepared = read_sample(source, item)
        meta = dict(**extractor.identity, data_quality=flags(item), source=dict(
            path=relative.as_posix(), sha256=digest(source), dataset=DATASET, dataset_revision=REVISION,
            id=item["id"], conversation=prepared["conversation"], split=item["split"], frames=item["frames"],
            source_start_s=prepared["start"], records=item["records"], participants=[
                record_info(key)[1] for key in item["records"]],
            reaction_labels=prepared["reaction_labels"] is not None))
        out = args.out / item["split"] / (item["id"] + ".safetensors")
        if out.exists():
            _, _, report = cached(out, expected_identity=meta)
            print(f"Cache hit {out}", flush=True)
        else:
            tensors, report = extractor.extract(prepared["audio"])
            tensors.update(timelines(item["frames"]))
            save_cache(out, meta, tensors, report)
            cached(out, expected_identity=meta)
        row = dict(id=item["id"], split=item["split"], seconds=item["frames"]/FPS, **report,
                   bytes=out.stat().st_size, cache=str(out.resolve()))
        rows.append(row)
        print(json.dumps(row), flush=True)
    if not args.sample:
        time = sum(row["mimi_s"] + row["temporal_s"] for row in rows)
        seconds = sum(row["seconds"] for row in rows)
        size = sum(row["bytes"] for row in rows)
        report = dict(model=extractor.identity, load=extractor.load_report, samples=rows, conversations=len(rows),
                      recorded_seconds=seconds, gpu_extraction_s=time, conversation_seconds_per_s=seconds/time,
                      cache_bytes=size, cache_bytes_per_minute=60*size/seconds)
        (args.out / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PILOT)
    parser.add_argument("--prepared", type=Path, default=DATA / "phase2/prepared")
    parser.add_argument("--out", type=Path, default=DATA / "phase4/features")
    parser.add_argument("--weights", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--mimi", type=Path, default=DEFAULT_MIMI)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample", help="select one manifest conversation by ID")
    parser.add_argument("--smoke", action="store_true", help="verify a two-second excerpt before the requested extraction")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
