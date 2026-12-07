"""Video -> G's 21-channel human-motion teacher (time_s, channels, human, human_valid).

Uses MediaPipe FaceLandmarker (52 ARKit-style blendshapes + head transform) instead of
Meta's Seamless pipeline, then normalizes exactly like speech_ai.human.seamless_to_human:
  head    : yaw/pitch/roll in degrees, centered on the median, / 30 deg   (+yaw = person's left, +pitch = up)
  gaze    : centered on the median, / (2.5 std)                          (+yaw = person's left, +pitch = up)
  16 AUs  : per-person 50th -> 99th percentile, clipped to [-1, 1]
Head-angle signs are checked against landmark geometry and flipped if needed.

usage: extract_face.py video.mp4 --crop X Y W H --out teacher.npz
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from speech_ai.human import AUS, HEAD_SCALE_DEG, HUMAN_CHANNELS, _robust  # noqa: E402

MODEL = Path(__file__).with_name("face_landmarker.task")


def mean(b, *names):
    return np.mean([b[n] for n in names], axis=0)


AU_FROM_BLENDSHAPES = {
    "inner_brow_raiser": lambda b: b["browInnerUp"],
    "outer_brow_raiser": lambda b: mean(b, "browOuterUpLeft", "browOuterUpRight"),
    "brow_lowerer": lambda b: mean(b, "browDownLeft", "browDownRight"),
    "upper_lid_raiser": lambda b: mean(b, "eyeWideLeft", "eyeWideRight"),
    "cheek_raiser": lambda b: mean(b, "cheekSquintLeft", "cheekSquintRight"),
    "lid_tightener": lambda b: mean(b, "eyeSquintLeft", "eyeSquintRight"),
    "nose_wrinkler": lambda b: mean(b, "noseSneerLeft", "noseSneerRight"),
    "upper_lip_raiser": lambda b: mean(b, "mouthUpperUpLeft", "mouthUpperUpRight"),
    "lip_corner_puller": lambda b: mean(b, "mouthSmileLeft", "mouthSmileRight"),
    "lip_corner_depressor": lambda b: mean(b, "mouthFrownLeft", "mouthFrownRight"),
    "lower_lip_depressor": lambda b: mean(b, "mouthLowerDownLeft", "mouthLowerDownRight"),
    "chin_raiser": lambda b: b["mouthShrugLower"],
    "lip_puckerer": lambda b: b["mouthPucker"],
    "lip_stretcher": lambda b: mean(b, "mouthStretchLeft", "mouthStretchRight"),
    "jaw_drop": lambda b: b["jawOpen"],
    "eyes_closed": lambda b: mean(b, "eyeBlinkLeft", "eyeBlinkRight"),
}
assert tuple(AU_FROM_BLENDSHAPES) == AUS


def run(video: Path, crop, out: Path):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    names, rows, mats, geo, valid = None, [], [], [], []
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if crop:
                x, y, w, h = crop
                frame = frame[y:y + h, x:x + w]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            r = lm.detect_for_video(image, int(round(i * 1000 / fps)))
            i += 1
            if not r.face_blendshapes:
                rows.append(None); mats.append(None); geo.append((np.nan, np.nan)); valid.append(False)
                continue
            bs = r.face_blendshapes[0]
            names = [c.category_name for c in bs]
            rows.append([c.score for c in bs])
            mats.append(np.array(r.facial_transformation_matrixes[0]))
            p = np.array([[q.x, q.y] for q in r.face_landmarks[0]])
            # Geometry for sign checks: nose x offset within the face width (person's left
            # appears on image right), and nose height between eye line and chin.
            left_cheek, right_cheek, nose, chin = p[234], p[454], p[1], p[152]
            eyes_y = (p[33, 1] + p[263, 1]) / 2
            geo.append(((nose[0] - (left_cheek[0] + right_cheek[0]) / 2) / abs(right_cheek[0] - left_cheek[0]),
                        (nose[1] - eyes_y) / (chin[1] - eyes_y)))
            valid.append(True)
    valid = np.array(valid)
    n = len(valid)
    B = np.zeros((n, len(names)))
    B[valid] = np.array([r for r in rows if r is not None])
    b = {name: B[:, k] for k, name in enumerate(names)}
    angles = np.zeros((n, 3))
    angles[valid] = Rotation.from_matrix(np.stack([m[:3, :3] for m in mats if m is not None])).as_euler("YXZ", degrees=True)
    geo = np.array(geo)

    # Sign checks: +yaw must move the nose toward image right... for the person's left, the
    # nose moves to the viewer's right; +pitch (look up) shortens nose-below-eyes ratio.
    signs = {}
    for k, (col, want) in {"yaw": (0, +1), "pitch": (1, -1)}.items():
        c = np.corrcoef(angles[valid, col], geo[valid, col])[0, 1]
        signs[k] = {"corr_with_landmarks": round(float(c), 3), "flipped": bool(np.sign(c) != want)}
        if np.sign(c) != want:
            angles[:, col] *= -1
    rest = np.median(angles[valid], axis=0)
    head = np.clip((angles - rest) / HEAD_SCALE_DEG, -1, 1)

    gaze = np.column_stack([
        (b["eyeLookOutLeft"] + b["eyeLookInRight"] - b["eyeLookInLeft"] - b["eyeLookOutRight"]) / 2,
        (b["eyeLookUpLeft"] + b["eyeLookUpRight"] - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2])
    g = gaze - np.median(gaze[valid], axis=0)
    g = np.clip(g / (2.5 * np.std(g[valid], axis=0) + 1e-6), -1, 1)
    aus = _robust(np.column_stack([AU_FROM_BLENDSHAPES[a](b) for a in AUS]), valid)
    human = np.column_stack([head, g, aus]).astype(np.float32)
    human[~valid] = 0
    time_s = np.arange(n) / fps
    np.savez_compressed(out, time_s=time_s, channels=np.array(HUMAN_CHANNELS), human=human,
                        human_valid=valid.astype(np.float32),
                        source=np.array("mediapipe_face_landmarker_on_out_of_domain_video"))
    np.savez_compressed(out.with_name(out.stem + "-raw.npz"), time_s=time_s, angles_deg=angles,
                        blendshapes=B, names=np.array(names), valid=valid)
    stats = {"video": str(video), "crop": crop, "fps": fps, "frames": n, "valid_fraction": float(valid.mean()),
             "head_rest_deg": rest.round(2).tolist(), "head_range_deg_5_95": np.ptp(np.percentile(angles[valid], [5, 95], axis=0), axis=0).round(1).tolist(),
             "sign_checks": signs}
    out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    run(a.video, a.crop, a.out)
