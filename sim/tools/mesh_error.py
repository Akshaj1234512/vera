#!/usr/bin/env python3
"""Per-group decimation error: exported visual mesh vs the raw CAD parts (mm).

Two one-sided surface distances, on points sampled uniformly by area:
  dec->raw : samples on the decimated surface (plus all its vertices) to the
             raw surface. Large = decimated surface sits where there is no CAD.
  raw->dec : samples on the raw surface to the decimated surface.
             Large = CAD detail that the decimated mesh lost.
Distances are exact point-to-triangle distances. Candidate triangles come
from a KD-tree over a barycentric grid on every triangle (step <= --spacing
mm); every triangle with a sample inside the provable search ball is tested. --check runs the metric on
undecimated groups too (should read ~0: that is the metric's noise floor).

Usage: mesh_error.py --mech mechanisms.json --assembly assembly.npz \
                     --meshes sim/assets/serviceable/meshes [--json out.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
import repo_paths as P  # noqa: E402  (sibling tool: default paths)


def sample(mesh, n, rng):
    """n area-uniform points; returns points and their triangle ids."""
    a = mesh.area_faces
    tri = rng.choice(len(a), size=n, p=a / a.sum())
    r = rng.random((n, 2))
    flip = r.sum(1) > 1
    r[flip] = 1 - r[flip]
    t = mesh.triangles[tri]
    p = t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0])
    return p, tri


def bary_grid(n):
    """Barycentric (u, v) grid with n subdivisions: (n+1)(n+2)/2 points."""
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    k = (i + j) <= n
    return np.stack([i[k], j[k]], 1) / n


class Surface:
    """Candidate sample cloud with guaranteed coverage: each triangle gets a
    barycentric grid whose step is <= spacing along every edge, so every point
    on every triangle has one of its own samples within `spacing`."""

    def __init__(self, mesh, spacing, rng=None):
        self.tris = mesh.triangles
        t = self.tris
        longest = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2).max(1)
        nsub = np.maximum(1, np.ceil(longest / spacing)).astype(int)
        pts, tid = [], []
        for n in np.unique(nsub):
            sel = np.flatnonzero(nsub == n)
            uv = bary_grid(n)  # (m, 2)
            tt = t[sel]
            p = (tt[:, None, 0] + uv[None, :, :1] * (tt[:, None, 1] - tt[:, None, 0])
                 + uv[None, :, 1:] * (tt[:, None, 2] - tt[:, None, 0]))
            pts.append(p.reshape(-1, 3))
            tid.append(np.repeat(sel, len(uv)))
        self.tid = np.concatenate(tid)
        self.spacing = spacing
        self.tree = cKDTree(np.vstack(pts))

    def distance(self, q, chunk=20000):
        """Exact distance from each q to the surface. The nearest sample gives
        an upper bound d0 on the true distance d*, and the closest triangle has
        one of its own samples within d* + spacing <= d0 + spacing, so testing
        every triangle with a sample in that ball is exact."""
        out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            qq = q[s:s + chunk]
            d0, _ = self.tree.query(qq, k=1, workers=-1)
            balls = self.tree.query_ball_point(qq, d0 + self.spacing + 1e-9, workers=-1)
            lens = np.fromiter((len(b) for b in balls), int, len(balls))
            qi = np.repeat(np.arange(len(qq)), lens)
            ti = self.tid[np.concatenate(balls).astype(np.int64)]
            pair = np.unique(qi * len(self.tris) + ti)  # dedupe (query, triangle)
            qi, ti = pair // len(self.tris), pair % len(self.tris)
            cp = trimesh.triangles.closest_point(self.tris[ti], qq[qi])
            dd = np.linalg.norm(cp - qq[qi], axis=1)
            best = np.full(len(qq), np.inf)
            np.minimum.at(best, qi, dd)
            out[s:s + chunk] = best
        return out


def stats(d):
    return {"median": float(np.median(d)), "p99": float(np.percentile(d, 99)), "max": float(d.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mech", default=P.MECH, type=Path)
    ap.add_argument("--assembly", default=P.ASSEMBLY, type=Path)
    ap.add_argument("--meshes", default=P.MESHES, type=Path, help="dir with bodies.json")
    ap.add_argument("--groups", nargs="*", help="only these groups (default all)")
    ap.add_argument("--samples", type=int, default=200000, help="query points per direction")
    ap.add_argument("--spacing", type=float, default=0.3, help="candidate grid step, mm")
    ap.add_argument("--json", type=Path, help="also write results here")
    ap.add_argument("--check", action="store_true",
                    help="measure undecimated groups too (noise-floor check)")
    a = ap.parse_args()

    mech = json.loads(a.mech.read_text())
    man = json.loads((a.meshes / "bodies.json").read_text())
    z = np.load(a.assembly)
    rng = np.random.default_rng(0)  # deterministic
    res = {}
    hdr = f"{'group':24s} {'faces':>7s} | {'dec->raw med':>12s} {'p99':>6s} {'max':>6s} | {'raw->dec med':>12s} {'p99':>6s} {'max':>6s}"
    print(hdr)
    for g in a.groups or list(mech["groups"]):
        b = man["bodies"][g]
        vs, fs, off = [], [], 0
        for p in mech["groups"][g]:
            v, f = z[f"{p} v"].astype(float), z[f"{p} f"].astype(np.int64)
            vs.append(v); fs.append(f + off); off += len(v)
        raw = trimesh.Trimesh(np.vstack(vs), np.vstack(fs), process=False)
        raw.update_faces(raw.nondegenerate_faces())
        # visual + visual_unplaced (export_meshes.py --unplaced) together make the group's mesh
        dec = trimesh.util.concatenate([trimesh.load(a.meshes / b[k], process=False)
                                        for k in ("visual", "visual_unplaced") if b.get(k)])
        dec = trimesh.Trimesh(dec.vertices * 1000 + np.asarray(b["pos_m"]) * 1000, dec.faces,
                              process=False)
        if b["faces_visual"] == b["faces_raw"] and not a.check:
            r = {"dec_to_raw": stats(np.zeros(1)), "raw_to_dec": stats(np.zeros(1)), "decimated": False}
        else:
            qd = np.vstack([sample(dec, a.samples, rng)[0], dec.vertices])
            qr = sample(raw, a.samples, rng)[0]
            r = {"dec_to_raw": stats(Surface(raw, a.spacing, rng).distance(qd)),
                 "raw_to_dec": stats(Surface(dec, a.spacing, rng).distance(qr)),
                 "decimated": True}
        r["faces"] = b["faces_visual"]
        res[g] = r
        d1, d2 = r["dec_to_raw"], r["raw_to_dec"]
        tag = "" if r["decimated"] else "  (not decimated)"
        print(f"{g:24s} {r['faces']:7d} | {d1['median']:12.3f} {d1['p99']:6.3f} {d1['max']:6.2f} | "
              f"{d2['median']:12.3f} {d2['p99']:6.3f} {d2['max']:6.2f}{tag}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
