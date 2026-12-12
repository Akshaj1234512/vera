"""Compare prepared tracks with short ranges of the original Meta PCM recordings."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess
from urllib.request import Request, urlopen

import numpy as np

from .manifest import FPS, load_manifest
from .prepare import AUDIO_RATE, pair_info


META_INDEX = ("https://raw.githubusercontent.com/facebookresearch/seamless_interaction/"
              "b61b0324461f05221659cc38a1130f854fdd2855/assets/filelist.csv")
META_SHA256 = "e8ecdfd690286502193489b638208b70d1834dc3e25e2145050618e14dd568dc"
META_AUDIO = "https://dl.fbaipublicfiles.com/seamless_interaction"


def get_catalog(path):
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(META_INDEX, timeout=30) as response:
            data = response.read(8_000_001)
    if sha256(data).hexdigest() != META_SHA256:
        raise ValueError("Meta catalog hash differs from the pinned revision")
    if not path.exists():
        path.write_bytes(data)
    return csv.DictReader(io.StringIO(data.decode()))


def compare_vad(base_url, file_id, start_s, released):
    url = f"{base_url}/metadata/vad/{file_id}.jsonl"
    with urlopen(url, timeout=20) as response:
        content = response.read(524_289)
    if len(content) > 524_288:
        raise ValueError(f"Meta VAD file exceeds audit limit: {file_id}")
    intervals = [json.loads(line) for line in content.splitlines() if line.strip()]
    time = start_s + (np.arange(len(released)) + 0.5) / FPS
    original = np.zeros(len(released), dtype=bool)
    for interval in intervals:
        original |= (time >= interval["start"]) & (time < interval["end"])
    joined = np.count_nonzero(original | released)
    return dict(meta_frames=int(original.sum()), uniLS_frames=int(released.sum()),
                differing_frames=int(np.count_nonzero(original != released)),
                intersection_over_union=float(np.count_nonzero(original & released) / joined) if joined else None)


class WaveRanges:
    def __init__(self, url):
        self.url = url
        raw = self.read(0, 511)
        if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            raise ValueError("Expected a RIFF/WAVE object")
        position, fmt = 12, None
        while position + 8 <= len(raw):
            tag, size = unpack_from("<4sI", raw, position)
            position += 8
            if tag == b"fmt " and size >= 16:
                kind, channels, self.rate, _, self.width, bits = unpack_from("<HHIIHH", raw, position)
                fmt = {(1, 16): "s16le", (3, 32): "f32le"}.get((kind, bits))
                if not fmt or channels != 1 or self.rate % AUDIO_RATE:
                    raise ValueError(f"Unsupported Meta PCM format: {kind, channels, self.rate, bits}")
            if tag == b"data" and fmt is not None:
                self.offset, self.end, self.fmt = position, position + size, fmt
                return
            position += size + size % 2
        raise ValueError("Meta WAVE headers not in the first 512 bytes")

    def read(self, start, end):
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=30) as response:
            if response.status != 206 or not re.fullmatch(fr"bytes {start}-{end}/\d+", response.headers.get("Content-Range", "")):
                raise ValueError("Meta audio server did not honor bounded range")
            data = response.read(end - start + 1)
        if len(data) != end - start + 1:
            raise ValueError("Truncated Meta audio range")
        return data

    def window(self, start, count):
        ratio = self.rate // AUDIO_RATE
        offset = self.offset + start * ratio * self.width
        end = offset + count * ratio * self.width
        if offset < self.offset or end > self.end:
            raise ValueError("Requested comparison window lies outside source audio")
        raw = self.read(offset, end - 1)
        out = subprocess.check_output(["ffmpeg", "-v", "error", "-f", self.fmt, "-ar", str(self.rate),
                                       "-ac", "1", "-i", "pipe:0", "-f", "f32le", "-ar", str(AUDIO_RATE), "pipe:1"],
                                      input=raw)
        result = np.frombuffer(out, dtype="<f4")
        if len(result) != count:
            raise ValueError("Unexpected length after verification-only 48 kHz to 16 kHz conversion")
        return result


def correlate(reference, search):
    """Maximum signed Pearson correlation over equal-length sliding windows."""
    ref = np.asarray(reference, dtype=np.float64)
    ref = ref - ref.mean()
    source = np.asarray(search, dtype=np.float64)
    size = 1 << (len(ref) + len(source) - 2).bit_length()
    prod = np.fft.rfft(ref[::-1], size) * np.fft.rfft(source, size)
    dot = np.fft.irfft(prod, size)[len(ref) - 1:len(source)]
    cumulative = np.r_[0, np.cumsum(source)]
    squares = np.r_[0, np.cumsum(source ** 2)]
    sums = cumulative[len(ref):] - cumulative[:-len(ref)]
    variance = squares[len(ref):] - squares[:-len(ref)] - sums ** 2 / len(ref)
    denom = np.sqrt(np.dot(ref, ref) * np.maximum(variance, 1e-20))
    scores = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 1e-12)
    best = int(np.argmax(scores))
    return best, float(scores[best])


def compare_anchors(audio, original, person, start_s, anchors, count, margin):
    matches = []
    for offset in anchors:
        window = audio[offset:offset + count]
        absolute = start_s * AUDIO_RATE + offset - margin
        results = [correlate(window, original[i][1].window(absolute, count + 2 * margin))
                   for i in (person, 1 - person)]
        shift, score = results[0]
        matches.append(dict(clip_seconds=offset / AUDIO_RATE, source_shift_ms=(shift - margin) * 1000 / AUDIO_RATE,
                            matching_score=score, opposite_score=results[1][1]))
    return matches


def strong_match(match):
    return match["matching_score"] >= .75 and match["matching_score"] - match["opposite_score"] >= .20


def verify(root, samples, output):
    output.mkdir(parents=True, exist_ok=True)
    source_ids = {k.rsplit("_", 2)[0] for row in samples for k in row["records"]}
    catalog = {r["file_id"]: r for r in get_catalog(output / "meta-filelist.csv") if r["file_id"] in source_ids}
    observations = []
    count, search_margin = AUDIO_RATE, AUDIO_RATE // 3
    for row in samples:
        _, _, start_s = pair_info(row)
        with np.load(root / "prepared" / row["split"] / (row["id"] + ".npz"), allow_pickle=False) as data:
            paired_audio, speaking = data["audio"], data["speaking"]
        original = []
        for key in row["records"]:
            info = catalog[key.rsplit("_", 2)[0]]
            url = f"{META_AUDIO}/{info['label']}/{info['split']}/audio/{info['file_id']}.wav"
            original.append((info, WaveRanges(url)))
        for person, (info, source) in enumerate(original):
            audio = paired_audio[person]
            # Independent early and late one-second anchors chosen by their own waveform energy.
            offsets = range(AUDIO_RATE, len(audio) - 2 * AUDIO_RATE + 1, AUDIO_RATE)
            midpoint = len(audio) // 2
            halves = ([i for i in offsets if i < midpoint], [i for i in offsets if i >= midpoint])
            anchors = [max(part, key=lambda i: np.mean(audio[i:i + count] ** 2)) for part in halves if part]
            matches = compare_anchors(audio, original, person, start_s, anchors, count, search_margin)
            evidence = dict(pair=row["id"], uniLS_split=row["split"], meta_split=info["split"], label=info["label"],
                            file_id=info["file_id"], original_rate=source.rate, matches=matches,
                            vad=compare_vad(source.url.split("/audio/", 1)[0], info["file_id"], start_s, speaking[person]))
            if not any(map(strong_match, matches)):
                # Sample bounded alternatives across the clip before calling an assignment ambiguous.
                supplemental = [i for i in range(2 * AUDIO_RATE, len(audio) - AUDIO_RATE, 2 * AUDIO_RATE)
                                if i not in anchors]
                evidence["supplemental_matches"] = compare_anchors(audio, original, person, start_s, supplemental,
                                                                    count // 2, AUDIO_RATE // 2)
            observations.append(evidence)
            print(json.dumps(evidence), flush=True)
    (output / "meta-audio-comparison.json").write_text(json.dumps(observations, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/faceplex/phase2"))
    parser.add_argument("--output", type=Path, default=Path("data/faceplex/phase2/verification"))
    parser.add_argument("--limit", type=int, default=6, help="maximum number of pilot pairs to check")
    args = parser.parse_args()
    verify(args.root, load_manifest(Path(__file__).with_name("pilot.json"))[:args.limit], args.output)
