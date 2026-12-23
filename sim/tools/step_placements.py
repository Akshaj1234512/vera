#!/usr/bin/env python3
"""Check the STEP assembly placements of named parts against assembly.npz and the joints.

Reads the full STEP with OCP's XCAF reader and composes every component location from the root
to each leaf explicitly (build123d's import_step moves a parent Compound but not its child
objects, so a leaf's own bounding_box() is in its parent's frame: do not use it for placement).

Reports, for the parts whose name contains --match (default "V5"):
  * the composed placement translation and every non-identity level on the path,
  * the leaf bounding-box centre in the global frame,
  * whether the centres all coincide (stacked, unplaced parts),
  * the distance between the two pitch axles (should be ~2 x 79 = 158 mm along the Pitch hinge axis),
and, for every part, whether the npz bounding box lies inside the STEP one (OCC boxes of
B-spline faces are loose, so "inside" is the agreement test, not equality).

Usage:
  step_placements.py --step "sim/assets/serviceable/step_raw/Serviceable hero head.step" \
      --mech cad/hero-head/serviceable-head/mechanisms.json \
      --npz cad/hero-head/serviceable-head/review/assembly.npz [--match V5] [--out sim/assets/serviceable/step_placements.json]
Read-only and idempotent. Takes ~40 s (STEP read).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
from OCP.collections import Sequence_TDF_Label
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopLoc import TopLoc_Location
from OCP.XCAFDoc import XCAFDoc_DocumentTool
import repo_paths as P  # noqa: E402  (sibling tool: default paths)


def read_leaves(step):
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    if r.ReadFile(str(step)) != IFSelect_RetDone:
        raise SystemExit(f"cannot read {step}")
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(lab):
        a = TDataStd_Name()
        return a.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), a) else ""

    def trans(loc):
        v = loc.Transformation().TranslationPart()
        return [v.X(), v.Y(), v.Z()]

    out = []

    def walk(lab, loc, path, levels):
        if st.IsAssembly_s(lab):
            comps = Sequence_TDF_Label()
            st.GetComponents_s(lab, comps)
            for i in range(1, comps.Length() + 1):
                c = comps.Value(i)
                cl = st.GetLocation_s(c)
                ref = TDF_Label()
                st.GetReferredShape_s(c, ref)
                walk(ref, loc.Multiplied(cl), path + [name(c) or name(ref)], levels + [trans(cl)])
        else:
            b = Bnd_Box()
            BRepBndLib.Add_s(st.GetShape_s(lab).Moved(loc), b)
            mn, mx = b.CornerMin(), b.CornerMax()
            out.append(dict(path=path, levels=levels, translation=trans(loc),
                            min=[mn.X(), mn.Y(), mn.Z()], max=[mx.X(), mx.Y(), mx.Z()]))

    roots = Sequence_TDF_Label()
    st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location(), [name(roots.Value(i))], [])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", default=P.STEP, type=Path)
    ap.add_argument("--mech", default=P.MECH, type=Path)
    ap.add_argument("--npz", default=P.ASSEMBLY, type=Path)
    ap.add_argument("--match", default="V5")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    mech = json.loads(a.mech.read_text())
    group_of = {p: g for g, ps in mech["groups"].items() for p in ps}
    z = np.load(a.npz)
    leaves = read_leaves(a.step)
    for lf in leaves:
        lf["part"] = [p for p in lf["path"] if p in group_of][-1]
        lf["group"] = group_of[lf["part"]]
        lf["centre"] = ((np.array(lf["min"]) + np.array(lf["max"])) / 2).tolist()
        v = z[lf["part"] + " v"]
        lf["npz_inside_step_box"] = bool((np.array(lf["min"]) <= v.min(0) + 0.01).all()
                                         and (np.array(lf["max"]) >= v.max(0) - 0.01).all())
    print(f"{len(leaves)} STEP leaves, all matched to mechanisms.json parts; "
          f"npz box inside STEP box for {sum(lf['npz_inside_step_box'] for lf in leaves)}")
    sel = [lf for lf in leaves if a.match in lf["part"]]
    print(f"\n{len(sel)} parts matching '{a.match}': group | part | non-identity placement levels | centre [mm]")
    for lf in sel:
        lv = [[round(c, 3) for c in t] for t in lf["levels"] if any(abs(c) > 1e-9 for c in t)]
        print(f"  {lf['group']:18s} {lf['part']:42s} {lv}  {[round(c, 1) for c in lf['centre']]}")
    C = np.array([lf["centre"] for lf in sel])
    if len(C):
        med = np.median(C, axis=0)
        stacked = [lf for lf in sel if np.linalg.norm(np.array(lf["centre"]) - med) < 6.0]
        print(f"\n{len(stacked)}/{len(sel)} centred within 6 mm of {np.round(med, 1).tolist()}")
    ax = {lf["part"]: np.array(lf["centre"]) for lf in sel if "pitch_axle" in lf["part"]}
    if len(ax) == 2:
        (n0, c0), (n1, c1) = ax.items()
        hinge = next(j for j in mech["joints"] if j["name"] == "Pitch hinge")
        print(f"pitch axles {n0} / {n1}: centres {np.round(c0, 1).tolist()} / {np.round(c1, 1).tolist()}, "
              f"{np.linalg.norm(c1 - c0):.1f} mm apart (expected ~{2 * abs(hinge['center'][0]):.0f} mm "
              f"along the Pitch hinge axis {hinge['axis']})")
    if a.out:
        a.out.write_text(json.dumps(leaves, indent=0) + "\n")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
