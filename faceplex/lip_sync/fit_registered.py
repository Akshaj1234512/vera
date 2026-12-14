"""Fit the FLAME 2020 speech subspace to registered, metric, head-local meshes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize
import torch

from ..adaptor.flame import Flame
from ..adaptor.lip_geometry import flame_lip_gap


def registered_template(path, flame):
    """Read a registered VOCA PLY and verify its triangle indexing."""
    with path.open("rb") as stream:
        header = []
        while line := stream.readline():
            header.append(line.strip())
            if line.strip() == b"end_header":
                break
        expected = [b"ply", b"format binary_little_endian 1.0", b"element vertex 5023",
                    b"property float x", b"property float y", b"property float z", b"element face 9976",
                    b"property list uchar int vertex_indices", b"end_header"]
        if header != expected:
            raise ValueError(f"Expected a binary registered VOCA PLY: {path}")
        points = np.frombuffer(stream.read(5023*3*4), dtype="<f4").reshape(5023, 3)
        triangles = np.frombuffer(stream.read(), dtype=[("count", "u1"), ("vertices", "<i4", (3,))])
    if not np.all(triangles["count"] == 3) or not np.array_equal(triangles["vertices"], flame.faces):
        raise ValueError("This template does not use the FLAME vertex and triangle indexing")
    return points


def fit_identity(flame, neutral):
    neutral = np.asarray(neutral)
    if neutral.shape != (5023, 3) or not np.isfinite(neutral).all():
        raise ValueError("Expected one finite head-local neutral FLAME mesh in metres")
    basis = flame.model.shapedirs.numpy()[..., :300].reshape(-1, 300).astype(np.float64)
    offset = (neutral - flame.model.v_template.numpy()).ravel()
    return lstsq(basis, offset, cond=1e-7, lapack_driver="gelsd")[0].astype(np.float32)


def fit_motion(flame, observations, neutral, *, mouth_vertices=None):
    """Keep identity fixed and fit expression and jaw X by vertex displacement."""
    observations = np.asarray(observations, dtype=np.float32)
    if observations.ndim != 3 or observations.shape[1:] != (5023, 3) or len(observations) == 0:
        raise ValueError("Expected registered head-local geometry with shape (frames, 5023, 3)")
    if not np.isfinite(observations).all():
        raise ValueError("Observed geometry must be finite")
    identity = fit_identity(flame, neutral)
    model = flame.model.requires_grad_(False)
    shape = torch.from_numpy(identity).expand(len(observations), -1)
    neutral_motion = np.zeros((1, 108), dtype=np.float32)
    fitted_neutral = flame.decode(neutral_motion, identity)[0]
    # Fit frame-to-neutral differences while preserving a single fitted identity.
    targets = observations - neutral + fitted_neutral
    weights = torch.ones(5023)
    if mouth_vertices is not None:
        # The scan is the reference for absolute contact. Preserve relative
        # displacement elsewhere so a neutral identity residual cannot drive motion.
        weights[mouth_vertices] = 6
        targets[:, mouth_vertices] = observations[:, mouth_vertices]
    targets = torch.from_numpy(targets)
    unit_jaw = neutral_motion.copy()
    unit_jaw[0, 103] = .001
    jaw = (flame.decode(unit_jaw, identity)[0] - fitted_neutral) / .001
    linear = np.column_stack([model.shapedirs.numpy()[..., 300:].reshape(-1, 100), jaw.ravel()])
    initial = lstsq(linear, (targets.numpy()-fitted_neutral).reshape(len(targets), -1).T,
                    cond=1e-6, lapack_driver="gelsd")[0].T
    initial[:, 100] = np.clip(initial[:, 100], 0., .4)
    steps = np.r_[np.ones(100), .05].astype(np.float32)

    def objective(x):
        value = torch.tensor(x.reshape(-1, 101), dtype=torch.float32, requires_grad=True)
        coefficients = value * torch.from_numpy(steps)
        vertices = model(shape=shape, expression=coefficients[:, :100], jaw_pose=coefficients[:, 100:])
        # Millimetre residuals with a weak coefficient penalty to select among near ties.
        error = ((1000 * (vertices - targets)).square() * weights[None, :, None]).mean(dim=(1, 2)).sum()
        error = error + 1e-7 * value.square().sum()
        error.backward()
        return float(error.detach()), value.grad.numpy().ravel().astype(np.float64)

    limits = [(None, None)]*100+[(0., .4/float(steps[-1]))]
    result = minimize(objective, (initial/steps).ravel(), jac=True, bounds=limits*len(targets),
                      method="L-BFGS-B", options={"maxiter": 160, "ftol": 1e-9, "gtol": 1e-5})
    if not np.isfinite(result.x).all():
        raise ValueError("The FLAME inverse fit returned invalid parameters")
    solution = result.x.reshape(-1, 101) * steps
    motion = np.zeros((len(solution), 108), dtype=np.float32)
    motion[:, :100], motion[:, 103] = solution[:, :100], solution[:, 100]
    return motion, identity, dict(optimizer_converged=bool(result.success), iterations=int(result.nit),
                                  termination=str(result.message), scaled_jacobian_condition=float(np.linalg.cond(linear*steps)))


def point_rms_mm(reference, output):
    return np.sqrt(np.mean(np.sum((1000*(reference-output))**2, axis=-1), axis=-1))


def check(template, out):
    out.mkdir(parents=True, exist_ok=True)
    flame = Flame()
    public = registered_template(template, flame)
    neutral = np.zeros((1, 108), dtype=np.float32)
    raw = flame.decode(neutral)[0]
    public_fit = flame.decode(neutral, fit_identity(flame, public))[0]
    rng = np.random.default_rng(75)
    identity = rng.normal(0, .3, 300).astype(np.float32)
    count, fps = 72, 60
    time = np.arange(count)/fps
    original = np.zeros((count, 108), dtype=np.float32)
    original[:, :100] = np.sin(2*np.pi*time[:, None]*rng.uniform(.5, 3, (1, 100)))*rng.normal(0, .25, (1, 100))
    original[:, 103] = .14 * np.sin(2*np.pi*time*2.25)**4
    reference = flame.decode(original, identity)
    estimate, recovered_identity, convergence = fit_motion(flame, reference, flame.decode(neutral, identity)[0])
    reconstructed = flame.decode(estimate, recovered_identity)
    target_lips, fit_lips = [1000*flame_lip_gap(flame.landmarks(v)) for v in (reference, reconstructed)]
    peaks = np.abs(target_lips-fit_lips)
    point_error = point_rms_mm(reference, reconstructed)
    diagnostics = dict(public_template_vertices=len(public), exact_template_triangle_order=True,
                       public_neutral_raw_rms_mm=float(point_rms_mm(public, raw)),
                       public_neutral_fitted_rms_mm=float(point_rms_mm(public, public_fit)),
                       controlled=dict(frames=count, fps=fps, **convergence,
                                       median_mesh_rms_mm=float(np.median(point_error)),
                                       max_mesh_rms_mm=float(point_error.max()),
                                       median_aperture_error_mm=float(np.median(peaks[:, 1])),
                                       max_aperture_error_mm=float(peaks[:, 1].max()),
                                       jaw_mae_rad=float(np.mean(np.abs(original[:, 103]-estimate[:, 103]))),
                                       expression_rmse=float(np.sqrt(np.mean((original[:, :100]-estimate[:, :100])**2))),
                                       target_near_zero_gap_frames=int((np.abs(target_lips[:, 1]) <= .5).sum()),
                                       agreement_near_zero_gap_frames=int(((np.abs(target_lips[:, 1]) <= .5)
                                                                          & (np.abs(fit_lips[:, 1]) <= .5)).sum())))
    assert diagnostics["controlled"]["median_mesh_rms_mm"] <= .25
    assert diagnostics["controlled"]["median_aperture_error_mm"] <= .5
    (out/"fit-control.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
    for name, verts in (("known", reference), ("fitted", reconstructed)):
        np.savez_compressed(out/f"{name}.npz", vertices=verts, faces=flame.faces, fps=fps)
    np.savez_compressed(out/"control.npz", time=time, original=original, fitted=estimate,
                        target_lips=target_lips, fit_lips=fit_lips, point_error=point_error)
    print(json.dumps(diagnostics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_voca_template", type=Path)
    parser.add_argument("out", type=Path)
    cfg = parser.parse_args()
    torch.set_num_threads(2)
    check(cfg.public_voca_template, cfg.out)
