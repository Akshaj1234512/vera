"""Calibrate Kian's actuators by render-then-track.
1. Kian's 'session' (normalization, like one Seamless participant): the rendered 3.5 min conversation of full Kian
   (deploy/render-kian-full-B0.mp4) -> MediaPipe -> per-channel median / 99th-percentile span, head & gaze rest.
2. Sweeps: each actuator alone across its range (13 values, held 0.5 s), rendered and tracked.
3. Effect of each actuator on the 21 face channels = least-squares slope per normalized actuator unit
   (+ the full measured curve, to show nonlinearity and side effects). Writes kian_calibration.json."""
import json, sys, subprocess
import numpy as np, cv2, mediapipe as mp
from scipy.spatial.transform import Rotation
sys.path.insert(0, "/data/akshaj/vera-g-demo/ood"); sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from extract_face import AU_FROM_BLENDSHAPES, MODEL
from speech_ai.human import AUS, HEAD_SCALE_DEG, HUMAN_CHANNELS

NAMES = ["neck_yaw", "neck_pitch", "eye_yaw_l", "eye_yaw_r", "eye_pitch_l", "eye_pitch_r", "eyelid_l", "eyelid_r", "brow_l", "brow_r", "jaw"]
LO = [-1.4, -0.5, -0.6, -0.6, -0.45, -0.45, -0.15, -0.15, -0.016, -0.016, -0.02]
HI = [1.4, 0.5, 0.6, 0.6, 0.45, 0.45, 0.8, 0.8, 0.032, 0.032, 0.45]
PAIRS = {"eye_yaw_l": "eye_yaw_r", "eye_pitch_l": "eye_pitch_r", "eyelid_l": "eyelid_r", "brow_l": "brow_r"}


def track(video):
    """Per frame: raw blendshape dict and head Euler angles (deg), or None if no face."""
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    opts = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    out, k = [], 0
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        while True:
            ok, fr = cap.read()
            if not ok: break
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int(k * 1000 / fps)); k += 1
            if r.face_blendshapes:
                b = {c.category_name: c.score for c in r.face_blendshapes[0]}
                ang = Rotation.from_matrix(np.array(r.facial_transformation_matrixes[0])[:3, :3]).as_euler("YXZ", degrees=True)
                ang[1] *= -1
                out.append((b, ang))
            else:
                out.append(None)
    return out, fps


def raw_channels(fr):
    b, ang = fr
    gaze = [(b["eyeLookOutLeft"] + b["eyeLookInRight"] - b["eyeLookInLeft"] - b["eyeLookOutRight"]) / 2,
            (b["eyeLookUpLeft"] + b["eyeLookUpRight"] - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2]
    return np.concatenate([ang, gaze, [AU_FROM_BLENDSHAPES[a](b) for a in AUS]])


def main():
    # 1. normalization from Kian's conversation session
    sess, _ = track("/data/akshaj/g-adapter/deploy/render-kian-full-B0.mp4")
    S = np.array([raw_channels(f) for f in sess if f is not None])
    med = np.median(S, 0); span = np.percentile(S, 99, 0) - med
    # floor: a channel Kian barely moves in conversation must not turn tracker noise into large effects
    span = np.maximum(span, 0.15)
    gstd = 2.5 * S[:, 3:5].std(0) + 1e-6
    def norm(x):
        y = np.empty(21); y[:3] = (x[:3] - med[:3]) / HEAD_SCALE_DEG
        y[3:5] = (x[3:5] - med[3:5]) / gstd
        y[5:] = (x[5:] - med[5:]) / np.where(span[5:] > 1e-6, span[5:], 1.0)
        return y
    print(f"session: {len(S)} tracked frames of {len(sess)}")
    # 2. sweeps (paired actuators moved together, as both sides of a face; left/right split evenly afterwards)
    groups = [n for n in NAMES if n not in PAIRS.values()]
    vals = {g: np.linspace(LO[NAMES.index(g)], HI[NAMES.index(g)], 13) for g in groups}
    HOLD = 10                                                        # 0.5 s per value at 20 Hz
    rows, labels = [], []
    for g in groups:
        for v in list(vals[g]) + [0.0]:
            q = np.zeros(11, np.float32); q[NAMES.index(g)] = v
            if g in PAIRS: q[NAMES.index(PAIRS[g])] = v
            rows += [q] * HOLD; labels.append((g, float(v)))
    Q = np.stack(rows); T = len(Q)
    np.savez("sweep.npz", time_s=(np.arange(T) + 1) * 0.05, kian_names=np.array(NAMES), kian_q=Q)
    subprocess.run([sys.executable.replace("rishabh/.venv", "rishabh/.venv"), "-c", "pass"])
    subprocess.run(["/data/akshaj/vera/.venv/bin/python", "/data/akshaj/vera-g-demo/play_on_kian.py", "sweep.npz", "--mode", "video",
                    "--start", "0", "--duration", str(T * 0.05 - 0.05), "--camera", "front_fixed", "--out", "sweep.mp4"],
                   check=True, env={"MUJOCO_GL": "egl", "PATH": "/usr/bin:/bin"}, capture_output=True)
    fr, fps = track("sweep.mp4")
    # sample the last frame of each hold (settled)
    meas = {}
    for i, (g, v) in enumerate(labels):
        k = min(int(((i + 1) * HOLD) * 0.05 * fps) - 2, len(fr) - 1)
        if fr[k] is not None: meas.setdefault(g, []).append((v, norm(raw_channels(fr[k]))))
    rest = norm(raw_channels(fr[min(int(HOLD * 0.05 * fps) * 14 - 2, len(fr) - 1)]))   # neck_yaw's trailing 0.0 = rest
    calib = {"channels": list(HUMAN_CHANNELS), "actuators": {}, "notes": "effect = d(channel)/d(normalized actuator), per side for paired actuators"}
    for g in groups:
        lo, hi = LO[NAMES.index(g)], HI[NAMES.index(g)]; m = max(abs(lo), abs(hi))
        vs = np.array([v for v, _ in meas[g]]) / m; ys = np.stack([y for _, y in meas[g]]) - rest
        core = np.abs(vs) <= 0.6                                           # tracker is unreliable at extreme poses
        vs, ys = vs[core], ys[core]
        slope = (vs[:, None] * ys).sum(0) / ((vs ** 2).sum() + 1e-9)          # through the rest pose
        resid = ys - vs[:, None] * slope
        noise = resid.std(0) + 1e-6
        slope = np.where(np.abs(slope) * 0.6 > 2 * noise, slope, 0.0)       # keep effects clearly above tracker noise
        share = 0.5 if g in PAIRS else 1.0
        for name in ([g, PAIRS[g]] if g in PAIRS else [g]):
            calib["actuators"][name] = {"effect": (slope * share).round(4).tolist(), "range_norm": [lo / m, hi / m], "scale": m,
                                        "curve": {"q": vs.round(3).tolist(), "channels": ys.round(3).tolist()}}
        top = np.argsort(-np.abs(slope))[:3]
        print(f"{g:12s} strongest measured effects: " + ", ".join(f"{HUMAN_CHANNELS[i]} {slope[i]:+.2f}" for i in top))
    json.dump(calib, open("kian_calibration.json", "w"))


if __name__ == "__main__":
    main()
