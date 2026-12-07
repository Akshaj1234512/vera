"""HuBERT-base features of each participant's own voice track, on the 20 Hz G/R clock.

For every Seamless participant folder (dev + test) writes a2f/feats/<folder>.npz with
  speech [n, 768] float16  (HuBERT layer 9, resampled to frame centers (k+0.5)*50 ms)
  rms    [n]               (log loudness, for reference)
aligned to that participant's stream.npz frames.
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import HubertModel

import sys
sys.path.insert(0, str(Path(__file__).parent))
import common as C
OUT = C.FEATS
LAYER, SR, CHUNK, PAD = 9, 16000, 20.0, 2.0


@torch.inference_mode()
def hubert_features(model, wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wav = wav.astype(np.float32)
    wav = (wav - wav.mean()) / (wav.std() + 1e-7)
    out, centers = [], []
    step, pad = int(CHUNK * SR), int(PAD * SR)
    for start in range(0, len(wav), step):
        lo, hi = max(0, start - pad), min(len(wav), start + step + pad)
        x = torch.from_numpy(wav[lo:hi])[None].cuda()
        h = model(x, output_hidden_states=True).hidden_states[LAYER][0].float().cpu().numpy()
        t = lo / SR + (np.arange(len(h)) + 0.5) * 0.02
        keep = (t >= start / SR) & (t < min(len(wav), start + step) / SR)
        out.append(h[keep]); centers.append(t[keep])
    return np.concatenate(out), np.concatenate(centers)


def main():
    OUT.mkdir(exist_ok=True)
    model = HubertModel.from_pretrained("facebook/hubert-base-ls960").cuda().eval()
    folders = [f for s in sys.argv[1:] for f in C.audio_folders(s)]
    import os
    folders = folders[int(os.environ.get("SHARD", 0))::int(os.environ.get("NSHARD", 1))]
    for i, folder in enumerate(folders):
        target = OUT / f"{folder.name}.npz"
        if target.exists():
            continue
        if not (folder / "audio-16k.wav").exists():
            print(f"skip {folder.name}: no audio", flush=True)
            continue
        wav, sr = sf.read(folder / "audio-16k.wav", dtype="float32", always_2d=True)
        assert sr == SR, sr
        wav = wav[:, 0]
        if len(wav) < SR:
            print(f"skip {folder.name}: audio shorter than 1 s", flush=True)
            continue
        # Participants without a face stream are still needed as someone's partner audio.
        stream = folder / "stream.npz"
        n = len(np.load(stream)["time_s"]) if stream.exists() else len(wav) // int(0.05 * SR)
        try:
            h, t = hubert_features(model, wav)
        except Exception as error:  # noqa: BLE001
            print(f"skip {folder.name}: {error}", flush=True)
            continue
        frame_t = (np.arange(n) + 0.5) * 0.05
        speech = np.stack([np.interp(frame_t, t, h[:, j]) for j in range(h.shape[1])], 1)
        hop = int(0.05 * SR)
        rms = np.array([np.sqrt(np.mean(wav[k * hop:(k + 1) * hop] ** 2) + 1e-10) for k in range(n)])
        np.savez(target, speech=speech.astype(np.float16), rms=np.log(rms).astype(np.float32))
        print(f"{i + 1}/{len(folders)} {folder.name} frames={n} audio_s={len(wav) / SR:.1f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
