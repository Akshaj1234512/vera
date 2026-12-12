"""Decode native UniLS motion with its FLAME 2020 implementation and landmarks."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import torch


DEFAULT_MODELS = Path("data/faceplex/models/flame2020")


class Flame:
    def __init__(self, folder=DEFAULT_MODELS):
        folder = Path(folder).resolve()
        repo = folder / "unils"
        if not (repo / "assets/flame_2020.pt").is_file():
            raise FileNotFoundError(f"Convert the official FLAME 2020 asset into {repo / 'assets/flame_2020.pt'}")
        # The two upstream decoder files are cached as namespace modules. The upstream
        # package initializer also loads a GPU renderer, which decoding does not need.
        decoder = repo / "core/libs/flame_model"
        if not all((decoder / name).is_file() for name in ("FLAME.py", "lbs.py")):
            raise FileNotFoundError(f"Missing pinned UniLS decoder under {decoder}")
        namespace = "_faceplex_unils_" + sha256(str(decoder).encode()).hexdigest()[:16]
        if namespace not in sys.modules:
            package = ModuleType(namespace)
            package.__path__ = [str(decoder)]
            sys.modules[namespace] = package
        decoder_type = import_module(f"{namespace}.FLAME").FLAMEModel
        self.model = decoder_type(n_shape=300, n_exp=100).eval()
        self.faces = self.model.get_faces().numpy()
        embedding = np.load(folder / "landmark_embedding.npy", allow_pickle=True, encoding="latin1").item()
        self.landmark_faces = self.faces[embedding["full_lmk_faces_idx"].reshape(68)]
        self.weights = embedding["full_lmk_bary_coords"].reshape(68, 3)
        if (self.model.v_template.shape != (5023, 3) or self.model.shapedirs.shape != (5023, 3, 400)
                or not np.allclose(self.weights.sum(axis=1), 1, atol=1e-4)
                or not np.isfinite(self.model.v_template.numpy()).all()):
            raise ValueError("Unexpected FLAME 2020 topology, basis, or landmark embedding")

    @torch.inference_mode()
    def decode(self, motion, shape=None, global_pose=True):
        x = np.asarray(motion, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 108 or len(x) == 0 or not np.isfinite(x).all():
            raise ValueError("Expected finite FLAME motion with shape (frames, 108)")
        if shape is not None:
            shape = np.asarray(shape, dtype=np.float32)
            if shape.size != 300 or not np.isfinite(shape).all():
                raise ValueError("Expected 300 finite FLAME identity coefficients")
            shape = torch.from_numpy(shape.reshape(1, 1, 300))
        frames = torch.from_numpy(x).unsqueeze(0)
        return np.concatenate([self.model.get_flame_verts(chunk, shape, with_headpose=global_pose)[0].numpy()
                               for chunk in frames.split(80, dim=1)])

    def landmarks(self, vertices):
        return np.einsum("...ijk,ij->...ik", vertices[..., self.landmark_faces, :], self.weights)
