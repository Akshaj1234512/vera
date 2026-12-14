"""Review an actual speaking turn before and after Phase 10B head stabilization.

This experiment reuses the frozen V3, frozen acoustic frontend, and Kian's
original 27-actuator MuJoCo model. It does not perform Phase 11 streaming.
"""

import json
from pathlib import Path

import numpy as np
import torch

from .head import stabilize_pose
from ..full_training.data import ROOT
from ..full_training.evaluate import Comparison
from ..full_training.review import input_audio, merge_mouth, panel_video
from ..refinement.acoustics import XLSR
from ..refinement.review import oral_motion
from ..simulator.motion import load_head
from ..adaptor.flame import Flame
from ..adaptor.physical import PhysicalAdaptor
from ..training_preparation.dataset import load_tensor


@torch.inference_mode()
def run(device="cuda:0", destination=None):
    """Compare true V3 output with an offline 1.3-frame Gaussian head filter.

    The chosen independent SemReact test window was selected for its high
    fraction of *own* speech, not by looking at model performance.
    """
    output = Path(destination) if destination else ROOT / "quality-repair"
    output.mkdir(parents=True, exist_ok=True)
    comp = Comparison(ROOT / "run/VERA-FacePlex-V3-Calibrated.pt", torch.device(device))
    key = "semreact-scaled-semreact-112-0-0"
    i = next(i for i, row in enumerate(comp.corpus.rows) if row["id"] == key)
    row = comp.corpus.rows[i]
    audio, own = input_audio(row)
    first, last = 200, 450  # 8-18 s of the original independent test dialogue.
    assert len(audio[0]) >= last * 640 and own.shape[1] >= last
    h = load_tensor(comp.corpus.path(i), "hidden").float()
    labels = comp.decisions("v3", h)
    pose = comp.motion("v3", h[first//2:last//2], labels[first//2:last//2])
    acoustics = XLSR(torch.device(device))
    mouth = oral_motion(comp.offline, acoustics, audio[0], torch.device(device))[first:last]
    original = merge_mouth(pose, mouth)
    stabilized = stabilize_pose(original)
    clipped_audio = audio[:, first*640:last*640]
    rig = load_head()
    physical = PhysicalAdaptor(Flame(), rig)
    np.savez_compressed(output / "head-before-after.npz", original=original,
                        stabilized=stabilized, original_q=physical.adapt(original),
                        stabilized_q=physical.adapt(stabilized), audio=clipped_audio)
    movie = output / "head-original-vs-stabilized.mp4"
    receipt = panel_video(movie, rig, physical, [original, stabilized], clipped_audio,
                          ["V3 original", "V3 stabilized (offline)"])
    def score(x):
        h=x[:,100:103]
        return dict(max_head_delta_deg=float(np.degrees(np.linalg.norm(np.diff(h,axis=0),axis=-1).max())),
                    p95_head_jerk_deg=float(np.degrees(np.percentile(np.linalg.norm(np.diff(h,n=3,axis=0),axis=-1),95))),
                    head_extent_deg=float(np.degrees(np.linalg.norm(h.max(0)-h.min(0)))))
    results=dict(sample=row["id"],source_window_seconds=[8,18],
                 own_speech_fraction=float(np.asarray(own[0,first:last]).mean()),
                 original=score(original),stabilized=score(stabilized),
                 movie=str(movie),receipt=receipt,
                 note="Symmetric offline filter uses nearby future frames; not a streaming model")
    (output / "head-comparison.json").write_text(json.dumps(results,indent=2,default=str)+"\n")
    print(json.dumps(results,indent=2,default=str),flush=True)


if __name__ == "__main__":
    run()
