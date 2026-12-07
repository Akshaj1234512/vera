"""CREMA-D -> (face motion, what people perceived from the face alone).
For every clip: MediaPipe blendshapes + head rotation -> G's 21 channels at 20 Hz, normalized per ACTOR
(same recipe as Seamless/anchor_inputs). Labels: face-only (queryType 2) crowd votes over
anger, disgust, fear, happy, neutral, sad, plus mean rated intensity.
Writes crema.npz: clips, actor, motion (object array of [T,21]), votes [N,6], n_votes, intensity."""
import sys
from multiprocessing import Pool
from pathlib import Path
import csv
import cv2, numpy as np, mediapipe as mp
from scipy.spatial.transform import Rotation
sys.path.insert(0, "/data/akshaj/vera-g-demo/ood"); sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from extract_face import AU_FROM_BLENDSHAPES, MODEL
from speech_ai.human import AUS, HEAD_SCALE_DEG, _robust

ROOT = Path("/data/akshaj/datasets/CREMA-D")
EMO = ["A", "D", "F", "H", "N", "S"]


def raw(path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    opts = mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                                                 running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1,
                                                 output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    bs, rot, ok, k = [], [], [], 0
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        while True:
            good, fr = cap.read()
            if not good: break
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)), int(k * 1000 / fps)); k += 1
            if r.face_blendshapes:
                bs.append([c.score for c in r.face_blendshapes[0]]); rot.append(np.array(r.facial_transformation_matrixes[0])[:3, :3]); ok.append(True)
            else:
                bs.append([0.0] * 52); rot.append(np.eye(3)); ok.append(False)
    if k == 0: return None
    names = [c for c in ("_neutral browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight "
             "eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft "
             "eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft "
             "mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft "
             "mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight "
             "mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight").split()]
    # resample 30 fps -> 20 Hz (nearest frame)
    t = (np.arange(int(k / fps * 20)) + 0.5) / 20
    idx = np.clip((t * fps).astype(int), 0, k - 1)
    return path.stem, np.array(bs, np.float32)[idx], np.stack(rot)[idx].astype(np.float32), np.array(ok)[idx], names


def channels(B, R, ok, names):
    b = {n: B[:, j] for j, n in enumerate(names)}
    ang = np.zeros((len(ok), 3)); ang[ok] = Rotation.from_matrix(R[ok]).as_euler("YXZ", degrees=True); ang[:, 1] *= -1
    head = np.clip((ang - np.median(ang[ok], 0)) / HEAD_SCALE_DEG, -1, 1)
    gaze = np.column_stack([(b["eyeLookOutLeft"] + b["eyeLookInRight"] - b["eyeLookInLeft"] - b["eyeLookOutRight"]) / 2,
                            (b["eyeLookUpLeft"] + b["eyeLookUpRight"] - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2])
    g = np.clip((gaze - np.median(gaze[ok], 0)) / (2.5 * np.std(gaze[ok], 0) + 1e-6), -1, 1)
    aus = _robust(np.column_stack([AU_FROM_BLENDSHAPES[a](b) for a in AUS]), ok)
    h = np.column_stack([head, g, aus]).astype(np.float32); h[~ok] = 0
    return h


if __name__ == "__main__":
    files = sorted((ROOT / "VideoFlash").glob("*.flv"))
    with Pool(48) as pool:
        res = [r for r in pool.map(raw, files, chunksize=8) if r is not None]
    names = res[0][4]
    actors = sorted({r[0].split("_")[0] for r in res})
    motion = {}
    for a in actors:                                    # normalize per actor, like per-person in Seamless
        rs = [r for r in res if r[0].startswith(a + "_")]
        L = np.cumsum([0] + [len(r[1]) for r in rs])
        h = channels(np.concatenate([r[1] for r in rs]), np.concatenate([r[2] for r in rs]), np.concatenate([r[3] for r in rs]), names)
        for i, r in enumerate(rs): motion[r[0]] = (h[L[i]:L[i + 1]], r[3])
    by_clip = {}
    with open(ROOT / "finishedResponses.csv") as f:
        for row in csv.DictReader(f):
            if row["queryType"] == "2":                    # face only
                by_clip.setdefault(row["clipName"], []).append(row)
    clips = sorted(c for c in motion if c in by_clip)
    votes = np.zeros((len(clips), 6), np.float32); inten = np.zeros(len(clips), np.float32)
    for i, c in enumerate(clips):
        lv = []
        for row in by_clip[c]:
            if row["respEmo"] in EMO: votes[i, EMO.index(row["respEmo"])] += 1
            try: lv.append(float(row["respLevel"]))
            except ValueError: pass
        inten[i] = np.mean(lv) if lv else np.nan
    np.savez_compressed("crema.npz", clips=np.array(clips), actor=np.array([c.split("_")[0] for c in clips]),
                        motion=np.array([motion[c][0] for c in clips], dtype=object),
                        valid=np.array([motion[c][1] for c in clips], dtype=object),
                        votes=votes, n_votes=votes.sum(1), intensity=inten)
    print(f"{len(clips)} clips, {len(actors)} actors, face-only votes per clip: mean {votes.sum(1).mean():.1f}; "
          f"face tracked {np.mean([motion[c][1].mean() for c in clips]):.0%} of frames")
