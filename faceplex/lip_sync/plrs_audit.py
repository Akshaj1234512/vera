"""Check the official frontend and PLRS timing with matched and mismatched audio."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile
import torch
import torchaudio

from ..adaptor.flame import Flame
from ..synthetic.select import PLRS_ROOT, audio_windows, fbank, load_plrs, score, vertices_at_30hz


ROOT = Path("data/faceplex/phase75")
DATA = ROOT.parent
OFFSETS = (-400, -200, 0, 200, 400)
FLOOR = .01


def shifted(audio, activity, ms):
    # Inputs share a 25 Hz grid, so these shifts change no fractional audio samples.
    delta = round(ms / 40)
    step = 640 * abs(delta)
    if delta > 0:
        return np.pad(audio[:-step], (step, 0)), np.pad(activity[:-delta], (delta, 0))
    if delta < 0:
        return np.pad(audio[step:], (0, step)), np.pad(activity[-delta:], (0, -delta))
    return audio, activity


def mel_rows(audio, activity, frontend="phase6"):
    waveform = torch.from_numpy(audio * np.repeat(activity, 640))[None]
    count = len(audio) * 6 // 16000
    if frontend in ("published", "phase6"):
        resample = (torchaudio.transforms.Resample(16000, 19200) if frontend == "published"
                    else lambda value: torchaudio.functional.resample(value, 16000, 19200))
        wav = resample(waveform)[0]
        chunks = wav[:count*3200].view(count, 3200)
    else:
        # Literal 16 kHz with frame boundaries on the very same 30 Hz grid.
        edges = np.rint(np.arange(count+1) * 16000 / 6).astype(int)
        chunks = [waveform[0, a:b] for a, b in zip(edges[:-1], edges[1:])]
    rms = np.array([float(chunk.square().mean().sqrt()) for chunk in chunks])
    return torch.stack([fbank(chunk) for chunk in chunks])[:, None], rms


def unit(x):
    return torch.nn.functional.normalize(x.mean(dim=1), dim=-1)


@torch.inference_mode()
def embedded(encoder, values, device):
    return torch.cat([unit(encoder(chunk.to(device))[0]).cpu() for chunk in values.split(32)])


def published_mel():
    # Read just the reference function from the hash-pinned local source.
    original = subprocess.check_output([
        "git", "-C", str(PLRS_ROOT/"source"), "show", "HEAD:evaluation/evaluate_PLRS.py"
    ], text=True)
    tree = ast.parse(original)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_audio_mel"]
    if len(functions) != 1:
        raise ValueError("Could not identify the official evaluator frontend")
    scope = {"torch": torch, "torchaudio": torchaudio}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "published/evaluate_PLRS.py", "exec"), scope)
    return scope["load_audio_mel"]


@torch.inference_mode()
def verify_parity(model, flame, audio, active, motion, out, device):
    our_mels, _ = mel_rows(audio, active, "published")
    phase6_mels, rms = mel_rows(audio, active)
    vertices = vertices_at_30hz(flame.decode(motion), len(our_mels)*5)
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp)/"gated.wav"
        wavfile.write(path, 16000, audio*np.repeat(active, 640))
        upstream = published_mel()(str(path))
        # The stock script drops the final block because it applies its four-frame
        # allowance to both streams. Compare exactly those reference rows.
        count = min(len(upstream), len(vertices)-4)//5
        theirs = torch.stack(upstream[:count*5:5])[:, None]
        local = our_mels[:count]
        mel_error = float((theirs-local).abs().max())
        assert mel_error < 1e-5, mel_error
        phase6_mel_error = float((theirs-phase6_mels[:count]).abs().max())

    mesh = torch.from_numpy(vertices[:count*5].reshape(count, 5, -1))
    ma, aa = model(mesh.to(device), theirs.to(device))
    official = (ma @ aa.T).diag().cpu()
    optimized = (embedded(model.encoder, mesh, device)*embedded(model.encoder_audio, local, device)).sum(-1)
    cosine_error = float((official-optimized).abs().max())
    if cosine_error > 3e-5:
        raise ValueError("Batched PLRS differs from the published normalized dot product")

    active_rows = rms > FLOOR
    official_masked = score(model, flame, motion, audio_windows(audio, active, FLOOR), device)
    full = torch.from_numpy(vertices.reshape(len(our_mels), 5, -1))
    masked = (embedded(model.encoder, full[active_rows], device) *
              embedded(model.encoder_audio, phase6_mels[active_rows], device)).sum(-1)
    phase6_error = abs(official_masked-float(masked.mean()))
    assert phase6_error < 1e-5
    return dict(shared_blocks=count, phase6_blocks=len(our_mels), mel_max_error=mel_error,
                cosine_max_error=cosine_error, phase6_functional_resample_mel_max_error=phase6_mel_error,
                phase6_masked_score=official_masked, phase6_fold_error=phase6_error)


def sketch_sources(data):
    synthetic = data/"phase6/synthetic-001"
    with np.load(synthetic/"audio.npz", allow_pickle=False) as a, np.load(synthetic/"motion.npz", allow_pickle=False) as m:
        audio, active = a["audio"], a["speaking"]
        yield "Synthetic A", audio, active, m["motion"][0], None
        yield "Synthetic B", audio[::-1].copy(), active[::-1].copy(), m["motion"][1], None
    folders = [
        ("S1304 P0120A", data/"phase2/prepared/val/V00_S1304_I00001187_P####_start_0032.npz",
         data/"phase2/raw/records"),
        ("S1322 P0071", data/"phase3/verification/raw-integration/prepared/test/V00_S1322_I00000006_P####_start_0000.npz",
         data/"phase3/verification/raw-integration/raw/records"),
    ]
    for name, path, raw in folders:
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as a:
            audio, active, motion = a["audio"], a["speaking"], a["motion"][0]
            record = a["record_keys"][0]
        with np.load(raw/f"{record}.npz", allow_pickle=False) as a:
            shape = a["shapecode"]
        peak = np.max(np.abs(audio)*np.repeat(active, 640, axis=1), axis=1)
        audio = audio * (.5 / np.maximum(peak, 1e-8))[:, None]
        yield name, audio, active, motion, shape


def run(out, device):
    out.mkdir(parents=True, exist_ok=True)
    model, flame = load_plrs(PLRS_ROOT, device), Flame()
    rows = {}
    for key, audio, active, motion, shape in sketch_sources(DATA):
        if not rows:
            parity = verify_parity(model, flame, audio[0], active[0], motion, out, device)
        n = len(audio[0])*6//16000
        signals = {str(ms): shifted(audio[0], active[0], ms) for ms in OFFSETS}
        signals["other"] = audio[1], active[1]
        configs = {
            "published": ("published", True, None, 1.),
            "phase6": ("phase6", True, None, 1.),
            "literal_16khz": ("native", True, None, 1.),
            "local_head": ("published", False, None, 1.),
            "half_gain": ("published", True, None, .5),
        }
        if shape is not None:
            configs["fitted_identity"] = "published", True, shape, 1.
        trace = {}
        mesh_features = {}
        audio_features = {}
        for label, (frontend, posed, identity, gain) in configs.items():
            geometry = posed, identity is not None
            if geometry not in mesh_features:
                verts = vertices_at_30hz(flame.decode(motion, identity, global_pose=posed), n*5)
                mesh_features[geometry] = embedded(model.encoder, torch.from_numpy(verts.reshape(n, 5, -1)), device)
            signal_config = frontend, gain
            if signal_config not in audio_features:
                audio_features[signal_config] = {}
                for condition, (a, mask) in signals.items():
                    mel, rms = mel_rows(a*gain, mask, frontend)
                    audio_features[signal_config][condition] = (embedded(model.encoder_audio, mel, device), rms)
            mel_rows_by_signal = audio_features[signal_config]
            gates = {k: x[1] > FLOOR for k, x in mel_rows_by_signal.items()}
            # Test an unchanged set of geometry rows, avoiding clipped edges in the lag sweep.
            valid = np.arange(n)
            interior = (valid >= 3) & (valid < n-3)
            fixed = gates["0"] & interior
            overlap = fixed & gates["other"]
            common = fixed & np.logical_and.reduce([gates[str(ms)] for ms in OFFSETS])
            values = {}
            for condition, (audio_embedding, _) in mel_rows_by_signal.items():
                cosine = (mesh_features[geometry]*audio_embedding).sum(-1).numpy()
                values[condition] = {
                    k: dict(n=int(mask.sum()), score=float(cosine[mask].mean()) if mask.any() else None)
                    for k, mask in (("moving_gate", gates[condition]), ("fixed_aligned_rows", fixed),
                                    ("common_active_rows", common), ("ungated_interior_rows", interior),
                                    ("partner_overlap_rows", overlap))
                }
            trace[label] = values
        rows[key] = trace
        print(key, {k: v["fixed_aligned_rows"]["score"] for k, v in trace["published"].items()}, flush=True)
    (out/"plrs-audit.json").write_text(json.dumps(dict(parity=parity, subjects=rows), indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.out, args.device)


if __name__ == "__main__":
    main()
