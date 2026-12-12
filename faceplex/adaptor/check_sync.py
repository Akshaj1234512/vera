"""Compare projected FLAME lips against bounded ranges of original Meta landmarks."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


META = "https://dl.fbaipublicfiles.com/seamless_interaction"
ANCHORS = [27, 28, 29, 30, 36, 39, 42, 45]
WINDOWS = ((0, "P0120A", 34., 38.5), (0, "P0120A", 43., 46.5),
           (1, "P0320A", 37., 38.5), (1, "P0320A", 45., 46.5))


def get_range(url, start, end):
    sent = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(sent, timeout=20) as response:
        if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
            raise ValueError("Meta server did not honor the bounded byte range")
        result = response.read(end - start + 1)
    if len(result) != end - start + 1:
        raise ValueError("Truncated Meta byte range")
    return result


def reference_points(participant, start, end):
    url = f"{META}/improvised/train/boxes_and_keypoints/keypoints/V00_S1304_I00001187_{participant}.npy"
    head = BytesIO(get_range(url, 0, 255))
    if np.lib.format.read_magic(head) != (1, 0):
        raise ValueError("Unsupported source landmark header")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(head)
    if fortran or shape[1:] != (133, 3) or dtype != np.dtype("<f4"):
        raise ValueError("Expected Meta COCO WholeBody keypoints at 30 fps")
    stride = 133 * 3 * dtype.itemsize
    first, last = int(np.floor((start - .25) * 30)), int(np.ceil((end + .25) * 30))
    payload = get_range(url, head.tell() + first * stride, head.tell() + last * stride - 1)
    return np.arange(first, last) / 30, np.frombuffer(payload, dtype=dtype).reshape(-1, 133, 3)[:, 23:91]


def aperture(x):
    corners = x[:, 54] - x[:, 48]
    width = np.linalg.norm(corners, axis=1)
    normal = np.column_stack((-corners[:, 1], corners[:, 0])) / width[:, None]
    upper = x[:, [61, 62, 63]].mean(axis=1)
    lower = x[:, [67, 66, 65]].mean(axis=1)
    return np.maximum(np.sum((lower - upper) * normal, axis=1) / width, 0.)


def compare(points, times, video, reference_times):
    # Estimate a single weak-perspective projection from the upper face, plus
    # translation from upper-face anchors per frame. No mouth points enter the fit.
    xy = np.column_stack([np.interp(times, reference_times, a) for a in
                          video[:, :, :2].reshape(len(video), -1).T]).reshape(-1, 68, 2)
    ref_center = xy[:, ANCHORS].mean(axis=1)
    fit_center = points[:, ANCHORS].mean(axis=1)
    a = (points[:, ANCHORS] - fit_center[:, None]).reshape(-1, 3)
    b = (xy[:, ANCHORS] - ref_center[:, None]).reshape(-1, 2)
    camera = np.linalg.lstsq(a, b, rcond=None)[0]
    fit = (points - fit_center[:, None]) @ camera + ref_center[:, None]
    ref_aperture = aperture(video[:, :, :2])
    fit_aperture = aperture(fit)
    width = np.linalg.norm(xy[:, 54] - xy[:, 48], axis=1)
    residual = np.linalg.norm(fit - xy, axis=2) / width[:, None]
    def lag_stats(signal):
        shifts = np.arange(-5, 6) / 25
        corr = [float(np.corrcoef(signal, np.interp(times + t, reference_times, ref_aperture))[0, 1])
                for t in shifts]
        best = int(np.nanargmax(corr))
        return dict(pearson_at_zero=corr[5], best_pearson=corr[best], best_offset_ms=float(shifts[best] * 1000),
                    peak_at_search_boundary=best in (0, len(shifts) - 1))

    frontal = points[:, :, :2] * [1., -1.]
    metrics = dict(frames=len(times), **lag_stats(fit_aperture), frontal_camera=lag_stats(aperture(frontal)),
                   upper_anchor_error_mouth_width=float(np.sqrt(np.mean(residual[:, ANCHORS] ** 2))),
                   lip_error_mouth_width=float(np.sqrt(np.mean(residual[:, 48:68] ** 2))))
    return metrics, fit_aperture, np.interp(times, reference_times, ref_aperture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path, help="directory containing validation FLAME meshes and audio")
    args = parser.parse_args()
    output = args.validation
    import wave
    with wave.open(str(output / "conversation.wav"), "rb") as audio:
        audio_tracks = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2").reshape(-1, 2)
    curves, results = [], []
    for track, participant, start, end in WINDOWS:
        suffix = "ab"[track]
        with np.load(output / f"flame-{suffix}.npz", allow_pickle=False) as archive:
            points = archive["landmarks"]
        times = np.arange(len(points)) / 25 + 32
        keep = (times >= start) & (times < end)
        reference_times, video = reference_points(participant, start, end)
        metrics, fit, reference = compare(points[keep], times[keep], video, reference_times)
        results.append(dict(participant=participant, start_s=start, end_s=end, **metrics))
        audio_frames = (audio_tracks[:, track].reshape(-1, 640).astype(float) / 32768)[keep]
        curves.append((times[keep], fit, reference, np.sqrt(np.mean(audio_frames ** 2, axis=1))))
    (output / "lip-sync-check.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), layout="constrained")
    for axis, (time, fit, video, audio), stats in zip(axes, curves, results):
        axis.plot(time, video, label="Meta video")
        axis.plot(time, fit, label="Projected FLAME")
        level = axis.twinx()
        level.fill_between(time, audio, color="grey", alpha=.2)
        level.set_ylabel("Audio RMS")
        axis.set(title=f"{stats['participant']} · r(0)={stats['pearson_at_zero']:.2f}, best {stats['best_offset_ms']:+.0f} ms",
                 ylabel="Lip gap / width", xlabel="Original media time (s)")
    axes[0].legend(loc="upper left")
    fig.savefig(output / "lip-sync-check.png", dpi=140)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
