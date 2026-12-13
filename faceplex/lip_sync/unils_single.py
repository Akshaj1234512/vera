"""Generate a diagnostic UniLS preview for one recorded microphone track."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
import torch

from ..data_quality.unils_probe import MODEL_DIR, SOURCE_REVISION, UNILS_SHA, load


@torch.inference_mode()
def infer(path, out, device):
    rate, raw = wavfile.read(path)
    if rate != 48000 or raw.ndim != 2 or raw.dtype != np.int16 or len(raw) < rate:
        raise ValueError("Expected the original 48 kHz multichannel Multiface speech recording")
    wave = raw.astype(np.float32)/32768
    rms = np.sqrt(np.mean(wave**2, axis=0))
    channel = int(np.argmax(rms))
    mono = resample_poly(wave[:, channel], 1, 3)
    mono *= .5 / np.max(np.abs(mono))
    frames = len(mono)//640
    audio = np.stack([mono[:frames*640], np.zeros(frames*640, dtype=np.float32)])
    model = load(MODEL_DIR, device)
    torch.manual_seed(0)
    pair = torch.from_numpy(audio)[None].to(device)
    motion = model.inference(audio=pair, tau=1., cfg=1.5)["pred_motion_code"][0].cpu().numpy()
    if motion.shape != (frames, 108) or not np.isfinite(motion).all():
        raise ValueError("Unexpected UniLS output")
    np.savez_compressed(out, motion=motion, audio=audio[0])
    info = dict(kind="single_speaker_diagnostic", source_audio_rate=rate, microphone_count=wave.shape[1],
                selected_microphone=channel, source_audio_duration_s=len(wave)/rate,
                missing_partner="zero input for model inference only", frames=frames, fps=25,
                source_revision=SOURCE_REVISION, checkpoint_sha256=UNILS_SHA, seed=0)
    out.with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    cfg = parser.parse_args()
    infer(cfg.wav, cfg.out, torch.device(cfg.device))
