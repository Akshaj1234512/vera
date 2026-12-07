"""Transcribe the interview (faster-whisper) and label each segment anchor/guest by
clustering speaker embeddings (SpeechBrain ECAPA) into 2 voices. Writes segments.json."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier

HERE = Path(__file__).parent
wav, sr = sf.read(HERE / "audio16k.wav", dtype="float32")

whisper = WhisperModel("large-v3", device="cuda", compute_type="float16")
segs, _ = whisper.transcribe(wav, language="en", vad_filter=True, word_timestamps=False)
segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segs]

enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"},
                                     savedir=str(HERE / ".ecapa"))
emb = []
for s in segs:
    x = torch.from_numpy(wav[int(s["start"] * sr):int(s["end"] * sr)])[None]
    e = enc.encode_batch(x.cuda())[0, 0].cpu().numpy()
    emb.append(e / np.linalg.norm(e))
emb = np.array(emb)

# 2-means on cosine embeddings, weighted by duration
dur = np.array([s["end"] - s["start"] for s in segs])
c = emb[[int(np.argmax(dur)), int(np.argmin(emb @ emb[int(np.argmax(dur))]))]]
for _ in range(50):
    lab = np.argmax(emb @ c.T, 1)
    c = np.array([(emb[lab == k] * dur[lab == k, None]).sum(0) for k in range(2)])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
# The guest (expert) talks most; the other voice is the anchor.
talk = [dur[lab == k].sum() for k in range(2)]
guest = int(np.argmax(talk))
for s, l, e in zip(segs, lab, emb):
    s["speaker"] = "guest" if l == guest else "anchor"
    s["confidence"] = round(float(e @ c[l] - e @ c[1 - l]), 3)
(HERE / "segments.json").write_text(json.dumps(segs, indent=1))
for s in segs:
    print(f"{s['start']:7.2f}-{s['end']:7.2f} {s['speaker']:6s} ({s['confidence']:+.2f}) {s['text'][:90]}")
