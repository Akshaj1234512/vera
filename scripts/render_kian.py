"""Render saved VERA motion on Kian's head (simulation/head_full.xml by default), optionally next to Samhita, with audio.

Each source is LABEL=PATH, where PATH is a run folder with control.npz (A2F, DyaPlex, observed-human and
loudness traces) or an .npz with ``commanded_q`` and ``channels`` (for example gr-replay's realized-motion.npz).
All sources are rendered over the same window and stacked left to right. Audio comes from ``--audio`` or the
first run folder's playback.wav / duplex.wav.

  python scripts/render_kian.py A2F=runs/a2f/ROLE Human=runs/observed/ROLE --start 20 --seconds 8 --out x.mp4
  python scripts/render_kian.py A2F=runs/a2f/ROLE --samhita --out a2f-samhita-vs-kian.mp4

By default Kian is the full-face model (``--face full``): all 27 Samhita channels, from neck yaw, pitch and roll to
eyes, lids, brows, jaw, lips, mouth corners, cheeks, nose and chin. ``--face basic`` uses head.xml's 11 actuators.

Next to the video it writes a JSON with each head's realized motion ranges (5th to 95th percentile).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "nvidia-audio2face-audio2emotion")]
from speech_ai.kian import FACE_CHANNELS, Kian, from_samhita  # noqa: E402

KIAN_LIP_MM_PER_RAD = 80.0  # measured on head.xml: 0.10 rad -> 8.2 mm, 0.20 -> 16.0, 0.45 -> 32.9


def load(path: Path):
    npz = path / "control.npz" if path.is_dir() else path
    with np.load(npz, allow_pickle=True) as z:
        t, q, ch = z["time_s"].astype(float), z["commanded_q"].astype(float), [str(c) for c in z["channels"]]
    dt = float(np.median(np.diff(t)))
    if not np.allclose(np.diff(t), dt, atol=1e-4):
        raise SystemExit(f"{npz}: needs a uniform command clock")
    audio = None
    if path.is_dir():
        audio = next((path / n for n in ("playback.wav", "duplex.wav") if (path / n).exists()), None)
    return t, q, ch, 1 / dt, audio


def label(text: str, size: int):
    font = ImageFont.load_default(size=max(12, size // 18))

    def draw(rgb):
        im = Image.fromarray(rgb)
        d = ImageDraw.Draw(im, "RGBA")
        x0, y0, x1, y1 = d.textbbox((8, 6), text, font=font)
        d.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0, 150))
        d.text((8, 6), text, font=font, fill=(255, 255, 255, 255))
        return np.asarray(im)
    return draw


def spread(x):
    lo, hi = np.percentile(x, [5, 95], axis=0)
    return hi - lo


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="LABEL=PATH (run folder with control.npz, or an .npz)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--audio", type=Path, help="override the audio track")
    p.add_argument("--samhita", action="store_true", help="also render the first source on Samhita's rig")
    p.add_argument("--size", type=int, default=400)
    p.add_argument("--camera", default="front", help="Kian XML camera, used as a still camera")
    p.add_argument("--zoom", type=float, default=1.6, help="Kian camera zoom (distance divisor)")
    p.add_argument("--face", choices=("full", "basic"), default="full",
                   help="full: head_full.xml, all 27 channels (lips, corners, cheeks, nose, chin, neck roll); "
                        "basic: head.xml's 11 actuators")
    a = p.parse_args()

    runs = []
    for s in a.sources:
        name, _, path = s.partition("=")
        if not path:
            p.error(f"{s}: expected LABEL=PATH")
        runs.append((name, Path(path), *load(Path(path))))
    audio_path = a.audio or next((r[6] for r in runs if r[6] is not None), None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    stats = {"start_s": a.start, "seconds": a.seconds, "audio": str(audio_path) if audio_path else None,
             "kian_lip_mm_per_rad": KIAN_LIP_MM_PER_RAD, "kian_face": a.face, "sources": {}}
    full = a.face == "full"
    kian = Kian(full=full)
    with TemporaryDirectory(dir=a.out.parent, prefix=".kian-") as tmp:
        tmp = Path(tmp)
        tiles = []
        for i, (name, path, t, q, ch, fps, _) in enumerate(runs):
            first = max(0, int(round((a.start - t[0]) * fps)))
            q = q[first:first + int(round(a.seconds * fps))]
            if not len(q):
                p.error(f"{path}: no commands in the requested window")
            row = {"path": str(path), "fps": fps, "frames": len(q)}
            if a.samhita and i == 0:
                from rig import Rig, lip_aperture
                lab = label(f"{name} on Samhita", a.size)
                video = tmp / "samhita.mp4"
                res = Rig().simulate(q, fps, video=video, size=a.size, camera="three_quarter", render_fps=25,
                                     overlay=lambda k, rgb: a.size if rgb is None else lab(rgb))
                sq = res["measured"]
                row["samhita"] = {
                    "lip_aperture_mm_p5_p95": float(spread(lip_aperture(res["landmarks"])) * 1000),
                    "jaw_deg_p5_p95": float(np.degrees(spread(sq[:, ch.index("jaw_open")]))),
                    "neck_yaw_deg_p5_p95": float(np.degrees(spread(sq[:, ch.index("neck_yaw")]))),
                    "neck_pitch_deg_p5_p95": float(np.degrees(spread(sq[:, ch.index("neck_pitch")]))),
                }
                tiles.append(video)
            video = tmp / f"kian{i}.mp4"
            kq = kian.simulate(from_samhita(q, ch, full=full), fps, video=video, size=a.size, camera=a.camera,
                               zoom=a.zoom, overlay=label(f"{name} on Kian" if a.samhita else name, a.size))["measured"]
            col = {n: kq[:, i] for i, n in enumerate(kian.actuators)}
            jaw = col["jaw"]
            row["kian"] = {
                "lip_gap_mm_p5_p95_est": float(spread(np.clip(jaw, 0, None)) * KIAN_LIP_MM_PER_RAD),
                "jaw_deg_p5_p95": float(np.degrees(spread(jaw))),
                "neck_yaw_deg_p5_p95": float(np.degrees(spread(col["neck_yaw"]))),
                "neck_pitch_deg_p5_p95": float(np.degrees(spread(col["neck_pitch"]))),
            }
            if full:
                row["kian"]["neck_roll_deg_p5_p95"] = float(np.degrees(spread(col["neck_roll"])))
                row["kian"]["face_mm_p5_p95"] = {n: round(float(spread(col[n])) * 1000, 3) for n in FACE_CHANNELS}
            stats["sources"][name] = row
            tiles.append(video)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
        for v in tiles:
            cmd += ["-i", str(v)]
        if audio_path:
            wav, sr = sf.read(audio_path, always_2d=True)
            s0 = int(round(a.start * sr))
            sf.write(tmp / "a.wav", wav[s0:s0 + int(round(a.seconds * sr))], sr)
            cmd += ["-i", str(tmp / "a.wav")]
        stack = "".join(f"[{k}:v]" for k in range(len(tiles))) + f"hstack=inputs={len(tiles)}[v]" if len(tiles) > 1 \
            else "[0:v]null[v]"
        cmd += ["-filter_complex", stack, "-map", "[v]"]
        if audio_path:
            cmd += ["-map", f"{len(tiles)}:a", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)]
        subprocess.run(cmd, check=True)
    a.out.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats["sources"], indent=1))


if __name__ == "__main__":
    main()
