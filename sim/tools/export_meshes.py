#!/usr/bin/env python3
"""Export per-group visual + collision meshes for the serviceable head.

Inputs  (CAD, mm, one global neutral frame):
  --mech      mechanisms.json   (groups -> parts, joints)
  --assembly  review/assembly.npz ("<part> v" float32 (N,3), "<part> f" int32 (M,3))
Outputs (metres, body-local frame) in --out:
  <group>.stl              decimated visual mesh (<= that group's face budget)
  <group>__cNNN.stl        one convex hull per part (collision)
  bodies.json              manifest: body frame pos, tree parent joint, files,
                           face counts before/after

Body frames: each group's frame sits at the centre of its tree parent joint
with identity orientation; the root (Neck base) sits at the origin. Because
all CAD data is in one global neutral frame, a group's local vertices are just
(global - body_pos). No rotations.

Tree parent joint: groups that are children of several joints (loop-closing
links) get the first joint in mechanisms.json order whose parent is already in
the tree (BFS from root). The other joints are loop closures, listed in
bodies.json["loop_joints"].

Unplaced parts (--unplaced step_placements.json): parts whose STEP placement is the
stacked, never-applied offset --unplaced-translation (default 0,16.5,-140 mm: the 32 V5
neck parts, NOTES.md Ask Xingrui #9) are written to a separate visual mesh
<group>__unplaced.stl, so the MJCF can put them in their own geom group and renders can
hide them. Same decimation as before (per-part targets are unchanged); a group whose parts
are all unplaced gets "visual": null. Collision hulls are unaffected.

Idempotent: every run rewrites all outputs and deletes files listed in the
previous bodies.json that are no longer produced.
"""
import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
import repo_paths as P  # noqa: E402  (sibling tool: default paths)

MM = 1e-3
# Visual face budgets; any group not listed gets --max-faces.
DEFAULT_GROUP_FACES = {"Head chassis": 200000, "Jaw": 50000}


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def spanning_tree(mech):
    groups = list(mech["groups"])
    children = {j["child"] for j in mech["joints"]}
    roots = [g for g in groups if g not in children]
    if roots != ["Neck base"]:
        sys.exit(f"expected the only root to be 'Neck base', got {roots}")
    tree = {"Neck base": None}  # group -> joint dict (None for root)
    q = deque(["Neck base"])
    while q:
        p = q.popleft()
        for j in mech["joints"]:
            if j["parent"] == p and j["child"] not in tree:
                tree[j["child"]] = j
                q.append(j["child"])
    missing = set(groups) - set(tree)
    if missing:
        sys.exit(f"groups unreachable from root: {sorted(missing)}")
    tree_names = {j["name"] for j in tree.values() if j}
    loops = [j["name"] for j in mech["joints"] if j["name"] not in tree_names]
    return tree, loops


def part_mesh(z, part):
    v = z[f"{part} v"].astype(np.float64)
    f = z[f"{part} f"].astype(np.int64)
    m = trimesh.Trimesh(v, f, process=False)
    m.merge_vertices()  # weld so the decimator sees connectivity
    m.update_faces(m.nondegenerate_faces())
    m.remove_unreferenced_vertices()
    return m


def allocate(face_counts, areas, budget, floor):
    """Per-part face targets, at least `floor`, never more than the part has,
    summing to <= budget. Weight = sqrt(area * raw faces): area alone starves
    curved parts (the CAD tessellator already spends faces where curvature
    is), raw faces alone hands huge budgets to tiny finely-meshed strips."""
    n = np.asarray(face_counts, float)
    if n.sum() <= budget:
        return n.astype(int)
    w = np.sqrt(np.maximum(np.asarray(areas, float), 1e-9) * n)
    lo, hi = 0.0, budget / w.min()
    for _ in range(60):  # bisection on the scale factor
        s = 0.5 * (lo + hi)
        t = np.minimum(n, np.maximum(floor, s * w))
        lo, hi = (s, hi) if t.sum() <= budget else (lo, s)
    return np.minimum(n, np.maximum(floor, lo * w)).astype(int)


def cluster(v, f, cell):
    """Vertex-clustering decimation on a grid of size `cell` (mesh units)."""
    keys = np.floor((v - v.min(0)) / cell).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    nv = inv.max() + 1
    cnt = np.bincount(inv, minlength=nv)[:, None]
    nvtx = np.stack([np.bincount(inv, v[:, k], nv) for k in range(3)], 1) / cnt
    nf = inv[f]
    ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[ok]
    nf = nf[np.unique(np.sort(nf, 1), axis=0, return_index=True)[1]]
    used, nf = np.unique(nf, return_inverse=True)
    return nvtx[used], nf.reshape(-1, 3)


def qem(v, f, target):
    """Quadric decimation, retried a few times since it can stop above target."""
    red = 1.0 - target / len(f)
    v2, f2 = v, f
    for _ in range(4):
        v2, f2 = fast_simplification.simplify(
            v.astype(np.float32), f.astype(np.int32), target_reduction=min(red, 0.9999))
        if len(f2) <= target:
            break
        new_red = 1.0 - (1.0 - red) * target / len(f2) * 0.95
        if new_red - red < 1e-4:
            break
        red = new_red
    return v2.astype(np.float64), f2


def decimate(v, f, target, weld0=0.1):
    """Simplify to <= target faces (v in mm).

    CAD tessellation has sub-0.1 mm sliver triangles that make quadric
    decimation stall far above target. Ladder: QEM alone; then weld vertices on
    a grid of weld0, 2*weld0, 4*weld0 ... mm followed by QEM, keeping the
    finest grid that reaches target; last resort, pure vertex clustering with
    the finest grid that reaches target.

    Returns (v, f, method) with method one of "copy", "qem",
    "weld<cell>mm+qem", "weld<cell>mm", "cluster<cell>mm"."""
    if len(f) <= target:
        return v, f, "copy"
    v2, f2 = qem(v, f, target)
    if len(f2) <= target:
        return v2, f2, "qem"
    size = float(np.ptp(v, 0).max())
    cell = weld0
    while cell < size / 4:
        cv, cf = cluster(v, f, cell)
        if len(cf) <= target:
            return cv, cf, f"weld{cell:g}mm"
        v2, f2 = qem(cv, cf, target)
        if len(f2) <= target:
            return v2, f2, f"weld{cell:g}mm+qem"
        cell *= 2
    v2 = v2.astype(np.float64)
    lo, hi = 0.0, float(np.ptp(v2, 0).max())
    best = cluster(v2, f2, hi)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        cv, cf = cluster(v2, f2, mid)
        if len(cf) <= target:
            hi, best = mid, (cv, cf)
        else:
            lo = mid
    return best[0], best[1], f"cluster{hi:.3g}mm"


def write_stl(path, v, f):
    trimesh.Trimesh(v, f, process=False).export(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mech", default=P.MECH, type=Path)
    ap.add_argument("--assembly", default=P.ASSEMBLY, type=Path)
    ap.add_argument("--out", default=P.MESHES, type=Path)
    ap.add_argument("--max-faces", type=int, default=20000,
                    help="visual face budget for groups without a --group-faces entry")
    ap.add_argument("--group-faces", action="append", default=[], metavar="GROUP=N",
                    help="per-group visual face budget, repeatable; overrides the "
                         f"defaults {DEFAULT_GROUP_FACES}")
    ap.add_argument("--part-floor", type=int, default=24,
                    help="min faces kept per part when decimating a group")
    ap.add_argument("--unplaced", type=Path, default=P.PLACEMENTS,
                    help="step_placements.json (step_placements.py): split off the unplaced parts "
                         "(default: the committed sim/assets/serviceable/step_placements.json)")
    ap.add_argument("--no-unplaced", action="store_true", help="do not split off the unplaced parts")
    ap.add_argument("--unplaced-translation", default="0,16.5,-140",
                    help="STEP placement translation [mm] that marks an unplaced part")
    a = ap.parse_args()
    unplaced = set()
    if a.no_unplaced:
        a.unplaced = None
    if a.unplaced:
        t0 = np.array([float(x) for x in a.unplaced_translation.split(",")])
        unplaced = {e["part"] for e in json.loads(a.unplaced.read_text())
                    if np.allclose(e["translation"], t0, atol=1e-6)}
        print(f"unplaced parts (STEP translation {t0.tolist()} mm): {len(unplaced)}")
    budgets = dict(DEFAULT_GROUP_FACES)
    for item in a.group_faces:
        g, _, n = item.rpartition("=")
        if not g or not n.isdigit():
            sys.exit(f"--group-faces expects GROUP=N, got {item!r}")
        budgets[g] = int(n)

    mech = json.loads(a.mech.read_text())
    z = np.load(a.assembly)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest_path = a.out / "bodies.json"
    old_files = set()
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for b in old.get("bodies", {}).values():
            old_files.update(x for x in (b["visual"], b.get("visual_unplaced")) if x)
            old_files.update(b["collision"])

    tree, loops = spanning_tree(mech)
    bodies, new_files = {}, set()
    unknown = set(budgets) - set(mech["groups"])
    if unknown:
        sys.exit(f"--group-faces names unknown groups: {sorted(unknown)}")
    print(f"{'group':28s} {'parts':>5s} {'faces in':>9s} {'faces out':>9s} {'budget':>7s} {'hulls':>5s}")
    for g in mech["groups"]:  # keep mechanisms.json order
        j = tree[g]
        pos_mm = np.zeros(3) if j is None else np.asarray(j["center"], float)
        parts = mech["groups"][g]
        meshes = [part_mesh(z, p) for p in parts]
        raw_faces = sum(int(z[f"{p} f"].shape[0]) for p in parts)
        budget = budgets.get(g, a.max_faces)
        targets = allocate([len(m.faces) for m in meshes], [m.area for m in meshes],
                           budget, a.part_floor)

        vs, fs, off = [], [], 0
        uvs, ufs, uoff = [], [], 0
        hulls, skipped, fallback = [], [], {}
        for p, m, t in zip(parts, meshes, targets):
            v, f, how = decimate(m.vertices, m.faces, int(t))
            if how not in ("copy", "qem"):
                fallback[p] = how
            if p in unplaced:
                uvs.append(v); ufs.append(f + uoff); uoff += len(v)
            else:
                vs.append(v); fs.append(f + off); off += len(v)
            try:
                h = trimesh.convex.convex_hull(m.vertices)
                if h.volume <= 0:
                    raise ValueError("zero volume")
                hulls.append((p, h))
            except Exception as e:  # flat / degenerate part
                skipped.append(f"{p} ({e.__class__.__name__})")
        n_faces = sum(len(f) for f in fs) + sum(len(f) for f in ufs)
        if n_faces > budget:  # floor pushed us over: one final group-level pass (mm)
            if ufs:
                sys.exit(f"{g}: group-level decimation pass would merge unplaced parts back in")
            V, F, how = decimate(np.vstack(vs), np.vstack(fs), budget)
            vs, fs = [V], [F]
            fallback["<group-level pass>"] = how

        s = slug(g)
        vis = vis_u = None
        n_vis = 0
        if fs:
            V, F = np.vstack(vs), np.vstack(fs)
            vis = f"{s}.stl"
            write_stl(a.out / vis, (V - pos_mm) * MM, F)
            n_vis += len(F)
        if ufs:
            V, F = np.vstack(uvs), np.vstack(ufs)
            vis_u = f"{s}__unplaced.stl"
            write_stl(a.out / vis_u, (V - pos_mm) * MM, F)
            n_vis += len(F)
        cols = []
        for i, (p, h) in enumerate(hulls):
            name = f"{s}__c{i:03d}.stl"
            write_stl(a.out / name, (h.vertices - pos_mm) * MM, h.faces)
            cols.append(name)
        new_files.update([x for x in (vis, vis_u) if x] + cols)
        bodies[g] = {
            "slug": s,
            "parent_joint": None if j is None else j["name"],
            "parent_group": None if j is None else j["parent"],
            "pos_m": (pos_mm * MM).tolist(),
            "visual": vis,
            "visual_unplaced": vis_u,
            "unplaced_parts": [p for p in parts if p in unplaced],
            "collision": cols,
            "collision_parts": [p for p, _ in hulls],
            "collision_skipped": skipped,
            "faces_raw": raw_faces,
            "faces_visual": int(n_vis),
            "faces_budget": budget,
            "decimation_fallback": fallback,
        }
        print(f"{g:28s} {len(parts):5d} {raw_faces:9d} {n_vis:9d} {budget:7d} {len(cols):5d}"
              + (f"  (no hull: {len(skipped)})" if skipped else "")
              + (f"  (weld/cluster fallback: {len(fallback)} parts)" if fallback else ""))

    manifest = {
        "source": {"mech": P.rel(a.mech), "assembly": P.rel(a.assembly)},
        "units": "m",
        "frame": "body frame at tree parent joint centre, identity orientation; root at origin",
        "max_faces_default": a.max_faces,
        "group_faces": {g: budgets[g] for g in mech["groups"] if g in budgets},
        "loop_joints": loops,
        "unplaced": {"source": P.rel(a.unplaced) if a.unplaced else None,
                     "translation_mm": a.unplaced_translation if a.unplaced else None,
                     "parts": sorted(unplaced)},
        "bodies": bodies,
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))
    for stale in sorted(old_files - new_files):
        (a.out / stale).unlink(missing_ok=True)
    tot_in = sum(b["faces_raw"] for b in bodies.values())
    tot_out = sum(b["faces_visual"] for b in bodies.values())
    print(f"{'TOTAL':28s} {'':5s} {tot_in:9d} {tot_out:9d} {'':7s} "
          f"{sum(len(b['collision']) for b in bodies.values()):5d}")
    print(f"tree: {len(bodies)} bodies, {len(loops)} loop-closing joints; wrote {a.out}")


if __name__ == "__main__":
    main()
