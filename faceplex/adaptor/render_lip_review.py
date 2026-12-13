"""Render mouth close-ups from the Phase 3 lip-closure verification traces."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render_flame import record as record_flame
from .render_pair import ffmpeg
from .verify_lip_closure import DATA, GAP
from .verify_media import decode_audio, probe
from ..real_motion.verify_source import correlate
from ..simulator.motion import Motion, load_head
from ..simulator.playback import record, set_camera


FPS = 25
RATE = 16000
PANEL = 416
PLOT = 144
BLUE = "#84c5ff"
ORANGE = "#ffd477"
GREEN = "#88e5b8"
BACKGROUND = "#171f2a"


def mouth_camera(camera, data):
    set_camera(camera, data)
    camera.lookat[:] = (.088, 0, data.body("head").xpos[2] - .047)
    camera.distance = .210
    camera.azimuth = 180
    camera.elevation = 0


def plot_strip(path, width, curves, title, markers=()):
    n = len(curves[0][0])
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    small = ImageFont.truetype("DejaVuSans.ttf", 12)
    graph_l, graph_r, graph_top, graph_bottom = 46, width - 20, 48, 117
    x = np.linspace(graph_l, graph_r, n)
    upper = max(3, max(float(np.ceil(y.max())) for y, _, _ in curves))
    height = graph_bottom - graph_top

    def coord(y):
        return graph_bottom - np.clip(y / upper, 0, 1) * height

    base = Image.new("RGB", (width, PLOT), BACKGROUND)
    draw = ImageDraw.Draw(base)
    draw.text((15, 4), title, font=font, fill="white")
    for value in (0, upper / 2, upper):
        yp = coord(value)
        draw.line((graph_l, yp, graph_r, yp), fill="#364557")
        draw.text((8, yp - 7), f"{value:g}", font=small, fill="#bbc7d5")
    draw.line((graph_l, coord(GAP), graph_r, coord(GAP)), fill="#6d7b89")
    for k, (y, label, color) in enumerate(curves):
        draw.line(list(zip(x, coord(y))), fill=color, width=2)
        draw.text((graph_l + k * ((width - 64) // len(curves)), 26), label, font=small, fill=color)
    for a, b, label in markers:
        for t in (a, b):
            px = graph_l + (graph_r - graph_l) * t * FPS / max(1, n - 1)
            draw.line((px, graph_top + 7, px, graph_bottom), fill="#857a9e")
        draw.text((graph_l + (graph_r - graph_l) * a * FPS / max(1, n - 1), graph_top - 3),
                  label, fill="#decbff", font=small)
    cmd = ["ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{PLOT}", "-r", str(FPS), "-i", "pipe:0", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-threads", "2", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as stream:
        for i, col in enumerate(x):
            im = base.copy()
            overlay = ImageDraw.Draw(im)
            overlay.line((col, graph_top, col, graph_bottom), fill="#e7edf5")
            overlay.text((max(graph_l, min(col - 20, graph_r - 45)), 122), f"{i / FPS:.2f} s",
                         font=small, fill="white")
            stream.stdin.write(im.tobytes())
        stream.stdin.close()
        if stream.wait():
            raise RuntimeError("Unable to encode the aperture plot")


def compose(output, inputs, labels, curves, title, audio, scratch, markers=()):
    frames = len(audio) * FPS // RATE
    assert len(audio) == frames * (RATE // FPS)
    audio = audio.reshape(len(audio), -1)
    channels = audio.shape[1]
    with wave.open(str(scratch / "audio.wav"), "wb") as writer:
        writer.setparams((channels, 2, RATE, 0, "NONE", "not compressed"))
        writer.writeframes(np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    plot = scratch / "aperture.mp4"
    plot_strip(plot, PANEL * len(labels), curves, title, markers)
    args, filters, panels = [], [], []
    for i, (path, panel_labels, offset) in enumerate(inputs):
        args.extend(("-i", path))
        for j, label in enumerate(panel_labels):
            name = f"v{i}p{j}"
            filters.append(f"[{i}:v]trim=start_frame={offset}:end_frame={offset + frames},setpts=PTS-STARTPTS,"
                           f"crop={PANEL}:{PANEL}:{j * PANEL}:0,"
                           f"drawtext=text='{label}':fontcolor=white:fontsize=18:box=1:boxcolor=black@0.7:"
                           f"x=10:y=10[{name}]")
            panels.append(f"[{name}]")
    filters += [f"{''.join(panels)}hstack=inputs={len(panels)}[panels]",
                f"[panels][{len(inputs)}:v]vstack=inputs=2[video]"]
    ffmpeg("-filter_complex_threads", 2, *args, "-i", plot, "-i", scratch / "audio.wav",
           "-filter_complex", ";".join(filters), "-map", "[video]", "-map", f"{len(inputs) + 1}:a",
           "-t", f"{frames / FPS:.9f}", "-c:v", "libx264", "-preset", "fast", "-crf", 19, "-threads", 4,
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", output)
    result = probe(output, frames, FPS, channels)
    decoded = decode_audio(output, channels)
    matches = []
    for reference, track in zip(audio.T, decoded.T):
        if not np.any(reference):
            continue
        firsts = [i for i in range(RATE // 4, len(audio) - RATE // 4, 640)
                  if i + RATE // 5 + 96 < len(track)]
        first = max(firsts, key=lambda i: np.sum(reference[i:i + RATE // 5] ** 2))
        offset, r = correlate(reference[first:first + RATE // 5], track[first-96:first+RATE//5+96])
        assert abs(offset - 96) <= 1 and r > .96
        matches.append(dict(offset_samples=offset - 96, correlation=r))
    result["audio_matches"] = matches
    return result


def render_review(directory, source):
    head = load_head()
    videos = directory / "videos"
    videos.mkdir(exist_ok=True)
    reports = {}
    specs = [
        ("lip-closure-before-vs-after", "P0045", 280, 366, "Lip aperture during a listening response", None),
        ("human-vs-flame-vs-kian-corrected", "P0320A", 320, 360, "Bilabial review near my membership",
         ((.94, 1.08, "my"), (1.12, 1.38, "membership"))),
        ("lip-closure-actuator-test", None, 0, 184, "Closure holds of 40, 80, 120, 200 and 400 ms", None),
        ("rapid-speech-before-vs-after", "P0071", 155, 252, "Rapid speech with two bilabial examples",
         ((.49, .61, "put"), (3.31, 3.49, "booked"))),
        ("lip-closure-held-out-conversation", "P0071", 0, 400, "Held-out conversation S1322", None),
    ]
    with TemporaryDirectory(dir=directory, prefix=".video-") as folder:
        work = Path(folder)
        for name, person, a, b, title, markers in specs:
            human = name.startswith("human")
            lap = work / ("actuators.mp4" if person is None else f"{person}-{human}.mp4")
            source_path = (directory / "actuator-test.npz" if person is None else
                           next(path for path in directory.glob(f"*_{person}_*.npz")
                                if not path.stem.endswith("-baseline")))
            with np.load(source_path) as inputs:
                before, after, sep = (inputs[k] for k in ("before", "after", "sep"))
                audio = inputs["audio"][a*640:b*640] if person else np.zeros((b-a)*640)
                curves = [(sep[0, 1, a:b, :, 2].max(1), "Before", BLUE),
                          (sep[1, 1, a:b, :, 2].max(1), "Corrected", ORANGE)]
                if human:
                    curves = [(inputs["source"][a:b].max(1), "FLAME", GREEN), curves[1]]
                if not lap.is_file():
                    # Render from the full stream so the excerpt keeps the original servo history.
                    record(head, [Motion(q[:b if person != "P0071" else len(q)], FPS)
                                  for q in ([after] if human else [before, after])],
                           lap, FPS, PANEL, None, camera_setup=mouth_camera)
            if name == "lip-closure-held-out-conversation":
                partner = next(path for path in directory.glob("*_P1127_*.npz") if
                               not path.stem.endswith("-baseline"))
                with np.load(partner) as track:
                    audio = np.column_stack((audio, track["audio"][a*640:b*640]))
            if human:
                original = work / "human.mp4"
                ffmpeg("-ss", "44.8", "-i", source, "-t", f"{(b-a)/FPS:g}", "-an",
                       "-vf", f"crop=416:416:345:184,fps={FPS},scale={PANEL}:{PANEL}",
                       "-c:v", "libx264", "-threads", 2, "-pix_fmt", "yuv420p", original)
                original_mesh = DATA / "phase3/validation/flame-b.npz"
                mesh = work / "excerpt.npz"
                with np.load(original_mesh) as geom:
                    values = dict(geom)
                    values["vertices"] = values["vertices"][a:b]
                    np.savez(mesh, **values)
                rendered = work / "flame.mp4"
                record_flame([mesh], rendered, PANEL, mouth_closeup=True)
                panels = [(original, ["Original video"], 0), (rendered, ["FLAME 2020"], 0),
                          (lap, ["Kian corrected"], a)]
            else:
                labels = (["Jaw only to neutral", "Coordinated jaw and lip slides"] if person is None else
                          ["Kian before", "Kian corrected"])
                panels = [(lap, labels, a)]
            output = videos / (name + ".mp4")
            reports[name] = compose(output, panels, [n for _, names, _ in panels for n in names], curves,
                                    title + " | Maximum central gap (mm)", audio, work, markers or ())
            print(output, reports[name], flush=True)
    (directory / "media.json").write_text(json.dumps(reports, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DATA / "phase3/lip-closure")
    parser.add_argument("--source", type=Path,
                        default=DATA / "phase2/verification/follow-up/P0320A-sparse.mp4")
    args = parser.parse_args()
    render_review(args.directory, args.source)


if __name__ == "__main__":
    main()
