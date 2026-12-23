#!/usr/bin/env python3
"""Render chosen parts raw (undecimated) next to their decimated version.

The decimated version is rebuilt with export_meshes.py's own allocate() +
decimate() for the part's group and budget (deterministic, so it is exactly
what is inside the exported group mesh). The script checks that and prints
the part's surface deviation. Context: the rest of the part's group (exported
visual mesh) is drawn translucent.

Layout: rows = views (side from +x, 3/4, rear-top); columns = raw | decimated
as exported | decimated at each --extra-budget (the same allocation rerun with
that group budget, e.g. 20000 = the previous default).

Usage: MUJOCO_GL=egl compare_part.py --mech mechanisms.json --assembly assembly.npz \
         --meshes sim/assets/serviceable/meshes --part Crown_sector_R4 --part Crown_sector_L4 \
         --extra-budget 20000 --out sim/out/check_rear_panel.png
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_meshes import DEFAULT_GROUP_FACES, allocate, decimate, part_mesh  # noqa: E402
from mesh_error import Surface, sample  # noqa: E402
import repo_paths as P  # noqa: E402  (sibling tool: default paths)

VIEWS = [("side (from +x)", 180.0, -5.0), ("3/4", 135.0, -18.0), ("rear-top", -90.0, -35.0)]


def render(meshes, ctx_path, lookat, dist, w, h):
    """meshes: list of (stl path, rgba). Context mesh drawn translucent."""
    assets = "".join(f'<mesh name="m{i}" file="{p}"/>' for i, (p, _) in enumerate(meshes))
    geoms = "".join(f'<geom type="mesh" mesh="m{i}" rgba="{c}"/>' for i, (_, c) in enumerate(meshes))
    xml = f"""<mujoco><visual><global offwidth="{w}" offheight="{h}"/>
      <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
      <asset><mesh name="ctx" file="{ctx_path}"/>{assets}</asset>
      <worldbody><light pos="0.3 0.6 0.5" dir="-0.3 -0.6 -0.5" directional="true" diffuse="0.5 0.5 0.5"/>
      <geom type="mesh" mesh="ctx" rgba="0.75 0.75 0.78 0.25" contype="0" conaffinity="0"/>{geoms}
      </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = []
    with mujoco.Renderer(m, h, w) as r:
        for _, az, el in VIEWS:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            r.update_scene(d, camera=cam)
            out.append(r.render())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mech", default=P.MECH, type=Path)
    ap.add_argument("--assembly", default=P.ASSEMBLY, type=Path)
    ap.add_argument("--meshes", default=P.MESHES, type=Path)
    ap.add_argument("--part", required=True, action="append")
    ap.add_argument("--out", default=P.OUT / "compare_part.png", type=Path)
    ap.add_argument("--extra-budget", type=int, action="append", default=[],
                    help="also show the part decimated with this group budget")
    ap.add_argument("--size", type=int, default=520)
    a = ap.parse_args()

    mech = json.loads(a.mech.read_text())
    man = json.loads((a.meshes / "bodies.json").read_text())
    z = np.load(a.assembly)
    group = {p: g for g, ps in mech["groups"].items() for p in ps}
    groups = {group[p] for p in a.part}
    if len(groups) != 1:
        sys.exit(f"parts must share one group, got {groups}")
    g = groups.pop()
    b = man["bodies"][g]
    budget = b.get("faces_budget", DEFAULT_GROUP_FACES.get(g, man.get("max_faces_default", 20000)))
    pos_mm = np.asarray(b["pos_m"]) * 1000

    parts = mech["groups"][g]
    pm = [part_mesh(z, p) for p in parts]
    fc, ar = [len(m.faces) for m in pm], [m.area for m in pm]
    targets = allocate(fc, ar, budget, 24)
    extra = {eb: allocate(fc, ar, eb, 24) for eb in a.extra_budget}
    grp = trimesh.util.concatenate([trimesh.load(a.meshes / b[k], process=False)
                                    for k in ("visual", "visual_unplaced") if b.get(k)])
    gtree = cKDTree(grp.vertices * 1000 + pos_mm)

    tmp = Path(tempfile.mkdtemp(prefix="compare_part_"))
    raw_l, dec_l, all_v = [], [], []
    ext_l = {eb: [] for eb in a.extra_budget}
    part_v = []
    for k, name in enumerate(a.part):
        i = parts.index(name)
        rv, rf = pm[i].vertices, pm[i].faces
        dv, df, how = decimate(rv, rf, int(targets[i]))
        miss = gtree.query(dv)[0].max()
        raw = trimesh.Trimesh(rv, rf, process=False)
        dec = trimesh.Trimesh(dv, df, process=False)
        rng = np.random.default_rng(0)
        d1 = Surface(raw, 0.3).distance(np.vstack([sample(dec, 100000, rng)[0], dv]))
        d2 = Surface(dec, 0.3).distance(sample(raw, 100000, rng)[0])
        lo, hi = rv.min(0), rv.max(0)
        print(f"{name}: group {g!r}, faces raw {len(rf)} -> decimated {len(df)} (target {targets[i]}, {how}); "
              f"bbox x {lo[0]:.1f}..{hi[0]:.1f} y {lo[1]:.1f}..{hi[1]:.1f} z {lo[2]:.1f}..{hi[2]:.1f} mm")
        print(f"   matches exported group mesh: max vertex offset {miss:.2e} mm")
        print(f"   dec->raw median/p99/max {np.median(d1):.3f}/{np.percentile(d1, 99):.3f}/{d1.max():.3f} mm; "
              f"raw->dec {np.median(d2):.3f}/{np.percentile(d2, 99):.3f}/{d2.max():.3f} mm")
        part_v.append(dv)
        variants = [(raw_l, (rv, rf), "raw"), (dec_l, (dv, df), "dec")]
        for eb, tg in extra.items():
            ev, ef, ehow = decimate(rv, rf, int(tg[i]))
            e1 = Surface(raw, 0.3).distance(np.vstack([sample(trimesh.Trimesh(ev, ef, process=False),
                                                              100000, rng)[0], ev]))
            e2 = Surface(trimesh.Trimesh(ev, ef, process=False), 0.3).distance(sample(raw, 100000, rng)[0])
            print(f"   @ group budget {eb}: {len(ef)} faces (target {tg[i]}, {ehow}); dec->raw "
                  f"{np.median(e1):.3f}/{np.percentile(e1, 99):.3f}/{e1.max():.3f}, raw->dec "
                  f"{np.median(e2):.3f}/{np.percentile(e2, 99):.3f}/{e2.max():.3f} mm")
            variants.append((ext_l[eb], (ev, ef), f"e{eb}_"))
        col = ["0.95 0.45 0.2 1", "0.25 0.55 0.95 1", "0.3 0.8 0.4 1"][k % 3]
        for lst, (v, f), tag in variants:
            p = tmp / f"{tag}{k}.stl"
            trimesh.Trimesh(v * 1e-3, f, process=False).export(p)
            lst.append((p, col))
        all_v.append(rv)

    # Context: exported group mesh minus the parts themselves (else they
    # z-fight with their own copy), back in global metres.
    gv_mm = grp.vertices * 1000 + pos_mm
    near = cKDTree(np.vstack(part_v)).query(gv_mm)[0] < 1e-3
    keep = ~near[grp.faces].all(1)
    ctx = tmp / "ctx.stl"
    trimesh.Trimesh(grp.vertices + pos_mm * 1e-3, grp.faces[keep], process=False).export(ctx)
    allv = grp.vertices + pos_mm * 1e-3
    lookat = 0.5 * (allv.min(0) + allv.max(0))
    dist = 2.1 * float(np.linalg.norm(allv.max(0) - allv.min(0))) / 2

    s = a.size
    cols = [render(raw_l, ctx, lookat, dist, s, s), render(dec_l, ctx, lookat, dist, s, s)]
    titles = ["RAW (assembly.npz, undecimated)", f"DECIMATED as exported (group budget {budget})"]
    for eb in a.extra_budget:
        cols.append(render(ext_l[eb], ctx, lookat, dist, s, s))
        titles.append(f"DECIMATED at group budget {eb}")
    sheet = Image.new("RGB", (len(cols) * s, len(VIEWS) * s + 30), "white")
    dr = ImageDraw.Draw(sheet)
    for c, title in enumerate(titles):
        dr.text((c * s + 10, 8), title, fill="black")
        for r_, img in enumerate(cols[c]):
            sheet.paste(Image.fromarray(img), (c * s, 30 + r_ * s))
            dr.text((c * s + 10, 36 + r_ * s), VIEWS[r_][0], fill="white")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print(f"parts: {', '.join(a.part)}  (colours: orange, blue, green in that order)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
