"""HuBERT layer-9 features (20 Hz, + log RMS) for every participant in the full dataset, sharded across GPUs.
Same recipe as dyaplex-lite/features.py. Output: feats/<participant>.npz. Resumable."""
import os, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, "/data/akshaj/dyaplex-lite")
from features import hubert_features, SR
from transformers import HubertModel

ROOT, OUT = Path("/data/akshaj/dyaplex-full/data"), Path("/data/akshaj/dyaplex-full/feats")
OUT.mkdir(exist_ok=True)
folders = sorted(p for p in ROOT.glob("*/*/V00_*") if (p / "audio-16k.wav").exists())
folders = folders[int(os.environ.get("SHARD", 0))::int(os.environ.get("NSHARD", 1))]
model = HubertModel.from_pretrained("facebook/hubert-base-ls960").cuda().eval()
for i, folder in enumerate(folders):
    target = OUT / f"{folder.name}.npz"
    if target.exists(): continue
    try:
        wav, sr = sf.read(folder / "audio-16k.wav", dtype="float32", always_2d=True); wav = wav[:, 0]
        if len(wav) < SR: continue
        stream = folder / "stream.npz"
        n = len(np.load(stream)["time_s"]) if stream.exists() else len(wav) // int(0.05 * SR)
        h, t = hubert_features(model, wav)
        ft = (np.arange(n) + 0.5) * 0.05
        idx = np.clip(np.searchsorted(t, ft), 1, len(t) - 1)                  # fast linear interpolation
        w = ((ft - t[idx - 1]) / (t[idx] - t[idx - 1] + 1e-9)).clip(0, 1)[:, None]
        speech = h[idx - 1] * (1 - w) + h[idx] * w
        hop = int(0.05 * SR); m = n * hop
        x = np.pad(wav, (0, max(0, m - len(wav))))[:m].reshape(n, hop)
        rms = np.log(np.sqrt((x ** 2).mean(1) + 1e-10))
        np.savez(target, speech=speech.astype(np.float16), rms=rms.astype(np.float32))
    except Exception as e:                                                   # noqa: BLE001
        print(f"skip {folder.name}: {e}", flush=True); continue
    if i % 200 == 0: print(f"shard {os.environ.get('SHARD')}: {i + 1}/{len(folders)}", flush=True)
print("shard done", os.environ.get("SHARD"), flush=True)
