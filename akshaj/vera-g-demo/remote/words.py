"""faster-whisper large-v3 with word timestamps -> words.json"""
import json, soundfile as sf
from faster_whisper import WhisperModel
wav, sr = sf.read("audio16k.wav", dtype="float32")
m = WhisperModel("large-v3", device="cuda", compute_type="float16")
segs, _ = m.transcribe(wav, language="en", vad_filter=True, word_timestamps=True)
w = [dict(start=x.start, end=x.end, word=x.word) for s in segs for x in s.words]
json.dump(w, open("words.json", "w")); print(len(w), "words")
