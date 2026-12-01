"""Drive Samhita's simulated head from any audio with NVIDIA Audio2Face-3D v3.0 (+ Audio2Emotion).

    .venv/bin/python run.py speech.wav                                   # landmark retarget, Claire, neutral
    .venv/bin/python run.py speech.m4a --emotion joy:0.8 --identity Mark --method direct --camera three_quarter
    .venv/bin/python run.py speech.wav --a2e                             # emotion track from Audio2Emotion v3.0
    .venv/bin/python run.py speech.wav --compare                         # all retarget methods side by side
    .venv/bin/python run.py speech.wav --set saccade_strength=0 --set lower_face_strength=1.4 --seed 3

Writes <out>/<name>.mp4 (labeled, with audio), <out>/<name>.npz (targets, measured joints, A2F
outputs) and <out>/<name>.json (metrics). Nothing here touches physical hardware.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

import behavior as BH
import pipeline as P
import retarget as RT
from a2f import ARKIT, load_audio
from rig import CHANNELS, HIGH, LOW, Rig

HERE = Path(__file__).resolve().parent
PANEL_W = 360
METERS = (("jaw", ("jaw_open",)), ("upper lip", ("upper_lip_raise",)), ("lower lip", ("lower_lip_drop",)),
          ("corner L", ("mouth_left_corner",)), ("corner R", ("mouth_right_corner",)),
          ("brow L", ("left_brow_raise",)), ("brow R", ("right_brow_raise",)),
          ("lid L", ("left_eyelid_close",)), ("lid R", ("right_eyelid_close",)),
          ("cheeks", ("left_cheek_raise", "right_cheek_raise")), ("chin", ("chin_protrude",)),
          ("eye yaw", ("left_eye_yaw", "right_eye_yaw")), ("eye pitch", ("left_eye_pitch", "right_eye_pitch")),
          ("neck pitch", ("neck_pitch",)), ("neck yaw", ("neck_yaw",)))


class Overlay:
    """Right-hand panel: title, emotion, top ARKit weights, measured actuator meters, waveform cursor."""

    def __init__(self, title: str, result: dict, samples: np.ndarray, rig: Rig, size: int):
        from PIL import ImageFont
        from matplotlib import get_data_path

        font = str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf")
        self.f12, self.f14 = ImageFont.truetype(font, 12), ImageFont.truetype(font, 14)
        self.title, self.result, self.rig, self.size = title, result, rig, size
        self.weights = result["blendshapes"]
        self.top = np.argsort(-self.weights.max(0))[:8]
        env = np.abs(samples)
        hop = max(1, len(env) // PANEL_W)
        self.wave = np.array([env[i * hop:(i + 1) * hop].max() for i in range(PANEL_W)])
        self.wave /= max(self.wave.max(), 1e-6)
        self.span = np.maximum(np.abs(LOW), np.abs(HIGH))

    def __call__(self, t, rgb):
        if rgb is None:
            return self.size + PANEL_W
        from PIL import Image, ImageDraw

        canvas = Image.new("RGB", (self.size + PANEL_W, self.size), "#0b1220")
        canvas.paste(Image.fromarray(rgb), (0, 0))
        d = ImageDraw.Draw(canvas)
        x0, y = self.size + 12, 8
        d.text((x0, y), self.title, font=self.f14, fill="#f8fafc"); y += 20
        emo = self.result["emotion"][min(t, len(self.result["emotion"]) - 1)]
        label = ", ".join(f"{P.EMOTIONS[i]} {emo[i]:.2f}" for i in np.argsort(-emo)[:2] if emo[i] > 0.02) or "neutral"
        d.text((x0, y), f"emotion: {label}", font=self.f12, fill="#fbbf24"); y += 18
        d.text((x0, y), "A2F ARKit weights (NVIDIA output)", font=self.f12, fill="#a5b7ce"); y += 16
        for i in self.top:
            v = float(self.weights[min(t, len(self.weights) - 1), i])
            d.text((x0, y), ARKIT[i][:18], font=self.f12, fill="#e2e8f0")
            d.rectangle((x0 + 130, y + 3, x0 + 330, y + 12), fill="#1f2a3a")
            d.rectangle((x0 + 130, y + 3, x0 + 130 + 200 * np.clip(v, 0, 1), y + 12), fill="#5eead4")
            y += 14
        y += 4
        d.text((x0, y), "measured rig joints (of range)", font=self.f12, fill="#a5b7ce"); y += 16
        q = self.rig.data.qpos[self.rig.qadr]
        for label, names in METERS:
            idx = [CHANNELS.index(n) for n in names]
            v = float(np.mean(q[idx] / self.span[idx]))
            d.text((x0, y), label, font=self.f12, fill="#e2e8f0")
            mid = x0 + 230
            d.rectangle((x0 + 130, y + 3, x0 + 330, y + 12), fill="#1f2a3a")
            end = mid + 100 * np.clip(v, -1, 1)
            d.rectangle((min(mid, end), y + 3, max(mid, end), y + 12), fill="#f472b6")
            d.line((mid, y + 1, mid, y + 14), fill="#64748b")
            y += 14
        base = self.size - 30
        for k, a in enumerate(self.wave):
            d.line((self.size + k, base - 20 * a, self.size + k, base + 20 * a), fill="#334155")
        frac = t / max(len(self.weights) - 1, 1)
        d.line((self.size + frac * PANEL_W, base - 24, self.size + frac * PANEL_W, base + 24), fill="#f8fafc")
        return np.asarray(canvas)


def plot(path: Path, title: str, result: dict, q: np.ndarray, arrays: dict, samples: np.ndarray) -> None:
    """Trajectory figure: audio, A2F ARKit heatmap, A2F vs rig lip aperture, commanded vs measured joints."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps = float(result["fps"])
    t = np.arange(len(q)) / fps
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [1, 2, 1.2, 2]})
    ax[0].plot(np.arange(len(samples)) / 16000, samples, lw=0.3, color="#64748b")
    ax[0].plot(t, arrays["envelope"] / max(arrays["envelope"].max(), 1e-9) * np.abs(samples).max(), color="#0f766e")
    ax[0].set_ylabel("audio")
    w = result["blendshapes"]
    top = np.argsort(-w.max(0))[:14]
    ax[1].imshow(w[:, top].T, aspect="auto", extent=(0, t[-1], len(top), 0), cmap="magma", vmin=0, vmax=1)
    ax[1].set_yticks(np.arange(len(top)) + 0.5, [ARKIT[i] for i in top], fontsize=7)
    ax[1].set_ylabel("A2F ARKit")
    a2f_ap = result["features"][:, 0]
    rig_ap = arrays["rig_features"][:, 0] * 1e3
    ax[2].plot(t, a2f_ap / max(np.abs(a2f_ap).max(), 1e-9), label="A2F lip aperture (norm.)", color="#7c3aed")
    ax[2].plot(t, rig_ap / max(np.abs(rig_ap).max(), 1e-9), label=f"rig lip aperture (norm., max {rig_ap.max():.2f} mm)",
               color="#db2777")
    ax[2].legend(fontsize=7, loc="upper right")
    span = np.maximum(np.abs(LOW), np.abs(HIGH))
    for name, color in (("jaw_open", "#0ea5e9"), ("lower_lip_drop", "#f97316"), ("mouth_left_corner", "#22c55e"),
                        ("left_brow_raise", "#a855f7"), ("left_eyelid_close", "#ef4444"), ("neck_pitch", "#64748b")):
        c = CHANNELS.index(name)
        ax[3].plot(t, q[:, c] / span[c], color=color, lw=0.8, ls="--")
        ax[3].plot(t, arrays["measured"][:, c] / span[c], color=color, lw=1.2, label=name)
    ax[3].set_ylabel("joint / range\n(dashed = command)")
    ax[3].legend(fontsize=7, ncol=3, loc="upper right")
    ax[3].set_xlabel("s")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("--identity", default="Claire", choices=("Claire", "James", "Mark"))
    ap.add_argument("--emotion", default=None, help="e.g. joy:0.8,amazement:0.3 (A2F's 10 emotions)")
    ap.add_argument("--a2e", action="store_true", help="emotion track from Audio2Emotion v3.0 (needs its weights)")
    ap.add_argument("--method", default="landmark", choices=P.METHODS)
    ap.add_argument("--compare", action="store_true", help="render every retarget method side by side")
    ap.add_argument("--gain", type=float, default=1.0, help="expression scale before retargeting")
    ap.add_argument("--jaw-gain", type=float, default=2.5)
    ap.add_argument("--head", default="prosody", choices=("none", "prosody"),
                    help="neck motion: none (A2F has no head output) or the prosody-driven component")
    ap.add_argument("--blink", action="store_true", help="add the idle blink component")
    ap.add_argument("--partner", type=Path, help="the other talker's audio: adds listening nods, gates partner "
                                                 "bleed out of the A2F input and mixes both into the video")
    ap.add_argument("--seed", type=int, default=0, help="diffusion noise seed")
    ap.add_argument("--set", action="append", default=[], metavar="PARAM=VALUE",
                    help="A2F animator parameter (see a2f.FaceParams), e.g. saccade_strength=0")
    ap.add_argument("--camera", default="front", choices=("front", "three_quarter", "mouth"))
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--out", type=Path, default=HERE / "outputs")
    args = ap.parse_args(argv)
    params = {k: float(v) for k, v in (s.split("=") for s in args.set)}
    samples = load_audio(args.audio)
    partner = load_audio(args.partner) if args.partner else None
    a2f_input = BH.gate_own_voice(samples, partner) if partner is not None else args.audio
    result = P.analyze(a2f_input, args.identity, args.emotion, args.seed, use_a2e=args.a2e,
                       tag=f"gated-{args.audio.stem}", **params)
    rig = Rig()
    fps = float(result["fps"])
    n = len(result["blendshapes"])
    head = BH.prosody_head(samples, fps, n) if args.head == "prosody" else None
    if partner is not None:
        nods, nod_times = BH.listening_nods(partner, fps, n)
        head = (np.zeros((n, 3)) if head is None else head)
        head[:, 1] += nods
        print(f"listening nods at {np.round(nod_times, 2).tolist()} s")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.audio.stem}-{args.identity}-{args.emotion or ('a2e' if args.a2e else 'neutral')}".replace(":", "")
    wav = args.out / f"{stem}.wav"
    mix = ["-i", str(args.partner), "-filter_complex", "amix=inputs=2:normalize=0"] if args.partner else []
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(args.audio), *mix, "-ac", "1", "-ar", "16000",
                    str(wav)], check=True)
    methods = P.METHODS if args.compare else (args.method,)
    import experiments as EX

    reports, videos = {}, []
    for method in methods:
        q = P.targets(result, method, rig, jaw_gain=args.jaw_gain, gain=args.gain, head=head)
        if args.blink:
            q = BH.add_blinks(q, fps, seed=args.seed)
        title = f"A2F-3D v3.0 / {args.identity} / {method} retarget"
        video = args.out / f"{stem}-{method}.mp4"
        overlay = Overlay(title, result, samples, rig, args.size)
        arrays = {}
        m = EX.rig_metrics(rig, result, q, samples, video=video, audio=wav, camera=args.camera, size=args.size,
                           overlay=overlay, arrays=arrays)
        plot(args.out / f"{stem}-{method}.png", title, result, q, arrays, samples)
        reports[method] = m
        videos.append(video)
        np.savez_compressed(args.out / f"{stem}-{method}.npz", targets=q, measured=arrays["measured"],
                            rig_features=arrays["rig_features"], blendshapes=result["blendshapes"],
                            features=result["features"], emotion=result["emotion"], fps=fps)
        print(f"{method}: {video}")
    if len(videos) > 1:
        grid = args.out / f"{stem}-compare.mp4"
        inputs = sum((["-i", str(v)] for v in videos), [])
        n = len(videos)
        layout = "|".join(f"{'0' if k % 2 == 0 else 'w0'}_{'0' if k < 2 else 'h0'}" for k in range(n))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *inputs, "-filter_complex",
                        "".join(f"[{k}:v]" for k in range(n)) + f"xstack=inputs={n}:layout={layout}[v]",
                        "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-movflags", "+faststart", str(grid)], check=True)
        print(f"compare: {grid}")
    (args.out / f"{stem}.json").write_text(json.dumps({"meta": result["meta"], "metrics": reports}, indent=2,
                                                       default=str) + "\n")


if __name__ == "__main__":
    main()
