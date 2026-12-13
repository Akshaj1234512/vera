"""Run the pinned pretrained UniLS generator on one recorded pair without rendering."""

import argparse
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
from scipy.signal import savgol_filter
import torch

from ..speech_features.extract import DATA, digest


MODEL_DIR = DATA/"models/unils"
SOURCE_REVISION = "9cad5969d6c05570d09222cdd0e7951d958243b1"
UNILS_SHA = "42a8005db9ea706eea23acb85e3a5062171ac9bda40c958ccc7f4ceeb90b4946"
WAV2VEC_SHA = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
WAV2VEC_CONFIG_SHA = "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac"


def load(root, device):
    source = root/"source"
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--untracked-files=no"], text=True)
    if revision != SOURCE_REVISION or dirty:
        raise ValueError("Expected a clean pinned upstream UniLS checkout")
    checkpoint = root/"UniLSLoRAGen.pt"
    config, encoder = root/"xls-r-300m/config.json", root/"xls-r-300m/pytorch_model.bin"
    for path, sha in ((checkpoint, UNILS_SHA), (encoder, WAV2VEC_SHA), (config, WAV2VEC_CONFIG_SHA)):
        if digest(path) != sha:
            raise ValueError(f"Unexpected checkpoint or config checksum for {path}")

    sys.path.insert(0, str(source.resolve()))
    # Avoid the upstream package initializer that imports PyTorch3D, a renderer only.
    # The real FLAME decoder remains importable by the upstream training code.
    package = ModuleType("core.libs.flame_model")
    package.__path__ = [str(source.resolve()/"core/libs/flame_model")]
    sys.modules[package.__name__] = package
    package.FLAMEModel = import_module("core.libs.flame_model.FLAME").FLAMEModel

    from core.models import build_model
    from core.models.modules import Wav2Vec2Model
    from omegaconf import OmegaConf
    from transformers import Wav2Vec2Config

    audio = Wav2Vec2Model(Wav2Vec2Config.from_json_file(config))
    # The outer XLS-R checkpoint also contains the pretraining/quantizer heads.
    audio_weights = torch.load(encoder, map_location="cpu", weights_only=True, mmap=True)
    audio.load_state_dict({k.removeprefix("wav2vec2."): v for k, v in audio_weights.items()
                           if k.startswith("wav2vec2.")}, strict=True)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    cfg = OmegaConf.create(ckpt["meta_cfg"])
    cfg.MODEL.PRETRAIN_PATH = None
    cfg.MODEL.VAE_CONFIG.STATS_PATH = str(source/"assets/talk_motion_stats.json")
    if ((cfg.DATASET.MOTION_FPS, cfg.DATASET.AUDIO_SAMPLE_RATE) != (25, 16000)
            or cfg.MODEL.AUDIO_ENCODER != "wav2vec"):
        raise ValueError("Unexpected UniLS checkpoint format or encoder")
    with patch.object(Wav2Vec2Model, "from_pretrained", return_value=audio):
        model = build_model(cfg.MODEL, init_submodule=False)
    audio_state = {"audio_encoder." + k: v for k, v in audio.state_dict().items()}
    if audio_state.keys() & ckpt["model"].keys():
        raise ValueError("The generator checkpoint unexpectedly includes encoder weights")
    model.load_state_dict(ckpt["model"] | audio_state, strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def infer(model, sample, role, out, seed):
    with np.load(sample, allow_pickle=False) as prepared:
        waveform = prepared["audio"]
        frames = prepared["motion"].shape[1]
        person = prepared["record_keys"][role].item()
        if (waveform.shape != (2, frames*640) or prepared["audio_rate"].item() != 16000
                or prepared["motion_fps"].item() != 25 or not np.isfinite(waveform).all()):
            raise ValueError("Expected an aligned 16 kHz, 25 FPS prepared pair")
    torch.manual_seed(seed)
    paired = torch.from_numpy(waveform[[role, 1-role]]).to(model.device)[None]
    previous = torch.zeros(1, max(model.patch_nums), model.motion_dim, device=model.device)
    prediction = model.inference(audio=paired, prev_motion_code=previous, tau=1.0, cfg=1.5)
    raw = prediction["pred_motion_code"][0].cpu().numpy()
    if raw.shape != (frames, 108) or not np.isfinite(raw).all():
        raise ValueError(f"Unexpected UniLS output: {raw.shape}")
    # Match the official infer_audio.py preview, keeping unsmoothed motion separately.
    preview = savgol_filter(raw, window_length=9, polyorder=3, axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(record=person, source_sha256=digest(sample), seed=seed, tau=1.0, cfg=1.5,
                    frames=frames, fps=25, source_revision=SOURCE_REVISION,
                    checkpoint_sha256=UNILS_SHA, wav2vec_sha256=WAV2VEC_SHA)
    np.savez_compressed(out, raw_motion=raw, preview_motion=preview, identity=json.dumps(identity))
    print(out, identity, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=DATA/"phase45/teacher")
    args = parser.parse_args()
    model = load(args.model_dir, args.device)
    for sample in args.samples:
        # The two pre-selected audit tracks are the first speaker in each frozen pair.
        infer(model, sample, 0, args.out/(sample.stem+".npz"), args.seed)


if __name__ == "__main__":
    main()
