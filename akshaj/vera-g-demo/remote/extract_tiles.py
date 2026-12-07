"""MediaPipe face blendshapes + head rotation for both Zoom tiles, every frame (parallel over chunks).
Tiles (1280x720 video): y 180..540, left x 0..640, right x 640..1280. Writes tiles_raw.npz."""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, "/data/akshaj/vera-g-demo/ood")
from extract_face import MODEL  # noqa: E402

HERE = Path(__file__).parent
VID = str(HERE / "interview.mp4")
TILES = {"left": (180, 540, 0, 640), "right": (180, 540, 640, 1280)}
NB = 52


def work(args):
    a, b, fps = args
    cap = cv2.VideoCapture(VID)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    opts = lambda: mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)), running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    lms = {k: mp.tasks.vision.FaceLandmarker.create_from_options(opts()) for k in TILES}
    out = {k: (np.zeros((b - a, NB), np.float32), np.zeros((b - a, 3, 3), np.float32), np.zeros(b - a, bool)) for k in TILES}
    names = None
    for i in range(b - a):
        ok, fr = cap.read()
        if not ok:
            break
        for k, (y0, y1, x0, x1) in TILES.items():
            rgb = cv2.cvtColor(np.ascontiguousarray(fr[y0:y1, x0:x1]), cv2.COLOR_BGR2RGB)
            r = lms[k].detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((a + i) * 1000 / fps))
            if r.face_blendshapes:
                names = [c.category_name for c in r.face_blendshapes[0]]
                out[k][0][i] = [c.score for c in r.face_blendshapes[0]]
                out[k][1][i] = np.array(r.facial_transformation_matrixes[0])[:3, :3]
                out[k][2][i] = True
    return a, out, names


if __name__ == "__main__":
    cap = cv2.VideoCapture(VID)
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    P = 24
    edges = np.linspace(0, n, P + 1).astype(int)
    with Pool(P) as pool:
        res = pool.map(work, [(edges[j], edges[j + 1], fps) for j in range(P)])
    res.sort(key=lambda r: r[0])
    names = next(r[2] for r in res if r[2])
    save = {"fps": fps, "names": np.array(names)}
    for k in TILES:
        save[f"{k}_bs"] = np.concatenate([r[1][k][0] for r in res])
        save[f"{k}_R"] = np.concatenate([r[1][k][1] for r in res])
        save[f"{k}_ok"] = np.concatenate([r[1][k][2] for r in res])
    np.savez_compressed(HERE / "tiles_raw.npz", **save)
    print("frames", n, "fps", fps, {k: round(float(save[f"{k}_ok"].mean()), 3) for k in TILES})
