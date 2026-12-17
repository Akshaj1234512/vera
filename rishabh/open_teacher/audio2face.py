"""Audio2Face-3D v2.3.1 (regression) teacher: learned jaw motion from agent audio.

Jaw block is 5 keypoints x (x,y,z); opening = yz displacement of the chin-most
keypoint from its rest pose, normalized by the 95th percentile. Caveats: frame
alignment assumes window-center timing; rest pose estimated by median (jaw is
closed most of the time). Offline teacher — causality handled at deployment.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from speech_ai.audio import extract, load_tracks
from speech_ai.gr_model import CHANNELS

JAW = CHANNELS.index("jaw")
EYE = CHANNELS.index("eye_yaw")
ORIGIN = "open_teacher_audio2face_v2.3.1_james_jaweyaw"
WIN, RATE16 = 8320, 16000
JAW_YZ = (163, 164)  # chin-most keypoint y,z within the 169-dim output
EYE_DIMS = (165, 167)  # the two varying eye dims; sign/axis unverified, mean across eyes


def infer_coeffs(agent_mono: np.ndarray, rate: int, onnx_path: Path) -> np.ndarray:
    if rate != RATE16:  # simple linear resample to 16 kHz
        agent_mono = np.interp(np.arange(0, len(agent_mono), rate / RATE16),
                               np.arange(len(agent_mono)), agent_mono).astype(np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    emo = np.zeros((1, 1, 26), dtype=np.float32)
    frames = []
    for s in range(0, len(agent_mono) - WIN + 1, 800):  # 800 samples = 50 ms hop
        buf = agent_mono[s:s + WIN][None, None, :]
        frames.append(sess.run(["result"], {"input": buf, "emotion": emo})[0][0, 0])
    return np.array(frames)


def write_teacher(partner: Path, agent: Path | None, stereo: bool, out: Path,
                  onnx_path: Path = Path("open-models/a2f3d-v2.3.1-james/network.onnx")) -> dict:
    audio = extract(*load_tracks(partner, agent, stereo))
    time_s = audio.time_s
    tracks = load_tracks(partner, agent, stereo)
    agent_samples, agent_rate = tracks[1] if tracks[1] is not None else tracks[0]
    coeffs = infer_coeffs(agent_samples[:, 0] if agent_samples.ndim > 1 else agent_samples,
                          agent_rate, onnx_path)
    yz = coeffs[:, JAW_YZ]
    disp = np.linalg.norm(yz - np.median(yz, axis=0), axis=1)
    opening = np.clip(disp / max(np.percentile(disp, 95), 1e-6), 0, 1)
    gaze = coeffs[:, EYE_DIMS].mean(axis=1)
    gaze = gaze - gaze.mean()  # NO amplitude normalization: values are ~radians;
    # amplifying clip-specific micro-jitter to full range creates pendulum artifacts
    # inference frame k centered at (k*800 + WIN/2)/16000 s == clock frame end (i+1)*0.05
    human = np.zeros((len(time_s), len(CHANNELS)), dtype=np.float32)
    valid = np.zeros(len(time_s))
    for k in range(len(opening)):
        i = int(round((k * 800 + WIN / 2) / RATE16 / 0.05)) - 1
        if 0 <= i < len(time_s):
            human[i, JAW] = opening[k]
            human[i, EYE] = np.clip(gaze[k], -1, 1)
            valid[i] = 1
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, time_s=time_s, channels=np.array(CHANNELS), human=human,
                        human_valid=valid, source=np.array(ORIGIN))
    report = {"origin": ORIGIN, "frames": len(time_s), "inferred_frames": len(coeffs),
              "jaw_opening_max": float(opening.max()), "coverage": float(valid.mean())}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report
