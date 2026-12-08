"""Register CAD P01 (assembly frame, cm) to Samhita's skin (sim frame, m); map the sim blush into CAD.

Writes reg.npz + target.json next to this script. Read-only w.r.t. all inputs.
"""
import json, struct, sys, zlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SP = HERE.parent
SIM = Path.home() / "vera-repo/samhita_sim"
TH = SIM / "thermochromic"


from io_utils import read_skn, read_png_alpha


def fit(A, B, scale=True):
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    s = (S * np.diag(D)).sum() / ((A - ca) ** 2).sum() if scale else 1.0
    return s, R, cb - s * R @ ca


def main():
    Vs, _, Fs = read_skn(SIM / "human_head_skin.skn")
    tree_s = cKDTree(Vs)
    P = json.load(open(SP / "p01_mesh.json"))
    Pv = np.array(P["v"]).reshape(-1, 3)
    Pv, inv = np.unique(Pv.round(4), axis=0, return_inverse=True)
    Pf = inv.reshape(-1, 3)
    cad = json.load(open(SP / "cad_export.json"))
    eyes_sim = json.load(open(SP / "sim_eyes.json"))
    # CAD eye-globe centres (sphere: bbox centre of mesh nodes)
    eye_cad = {}
    for s in "LR":
        g = np.array(cad[f"R_eye_globe_{s}:1"][0]).reshape(-1, 3)
        eye_cad[s] = (g.min(0) + g.max(0)) / 2
    # CAD left = -X (robot's left) ; sim left = +y
    R0 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]])
    A = np.array([eye_cad["L"], eye_cad["R"]]); B = np.array([eyes_sim["left"], eyes_sim["right"]])
    s0 = np.linalg.norm(B[0] - B[1]) / np.linalg.norm(A[0] - A[1])
    t0 = B.mean(0) - s0 * R0 @ A.mean(0)
    print("eye-anchored init scale (m/cm)", s0)
    # trimmed similarity ICP of P01 vertices (outer surface only: points whose skin match is close)
    s, R, t = s0, R0, t0
    for it in range(60):
        X = s * Pv @ R.T + t
        d, j = tree_s.query(X)
        k = d < np.percentile(d, 80)
        s, R, t = fit(Pv[k], Vs[j[k]])
    X = s * Pv @ R.T + t
    d, _ = tree_s.query(X)
    print(f"global ICP: scale {s:.6f} m/cm (sim = {100*s:.4f} x CAD), median {1e3*np.median(d):.2f} mm, p80 {1e3*np.percentile(d,80):.2f} p90 {1e3*np.percentile(d,90):.2f}")
    rot_deg = np.degrees(np.arccos((np.trace(R0.T @ R) - 1) / 2))
    print("rotation vs axis-swap", round(rot_deg, 2), "deg")
    for s_, nm in (("L", "left"), ("R", "right")):
        e = s * R @ eye_cad[s_] + t
        print(f"eye {nm}: CAD->sim {np.round(e,4)} vs sim {np.round(eyes_sim[nm],4)}  diff mm {np.round(1e3*(e-eyes_sim[nm]),1)}")
    # local refinement: cheeks + eyes region (best local fit; the global fit is kept in global/ as the uncertainty reference)
    m = (Pv[:, 2] > 9) & (Pv[:, 2] < 15.5) & (np.abs(Pv[:, 0]) > 1.5) & (Pv[:, 1] > 2)
    for it in range(40):
        dd, j = tree_s.query(s * Pv[m] @ R.T + t); k = dd < np.percentile(dd, 80); s, R, t = fit(Pv[m][k], Vs[j[k]])
    dd, _ = tree_s.query(s * Pv[m] @ R.T + t); d = dd
    print(f"local ICP (cheeks+eyes): scale {100*s:.4f}, median {1e3*np.median(dd):.2f} mm, p90 {1e3*np.percentile(dd,90):.2f}")
    for s_, nm in (("L", "left"), ("R", "right")):
        e = s * R @ eye_cad[s_] + t
        print(f"eye {nm}: diff mm {np.round(1e3*(e-eyes_sim[nm]),1)}")
    np.savez(HERE / "reg.npz", s=s, R=R, t=t, Pv=Pv, Pf=Pf)
    json.dump(dict(scale=s, R=R.tolist(), t=t.tolist(), med_mm=1e3 * float(np.median(d))), open(HERE / "reg.json", "w"), indent=1)


if __name__ == "__main__":
    main()
