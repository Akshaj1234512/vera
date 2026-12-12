"""Open two brows' behind-skin pass-throughs in the original pocketed liners."""

from geometry import *
from build123d import import_step, export_step, Solid, Plane, Color

out = HERE / "replacements"
out.mkdir(exist_ok=True)
changed = {}
for side, sg in [("L", -1), ("R", 1)]:
    n = "Pocketed Chassis_liner_" + side + "0"
    stock = import_step(
        HERE.parents[1] / "vera-full-servo-face" / "parts" / (n + ".step")
    )
    bore = Solid.make_cylinder(
        2.04, 13, Plane(origin=(2.8 * sg, -36.0, 22.0), z_dir=(0, 1, 0))
    )
    part = stock.cut(bore)
    print(n, stock.volume - part.volume, len(part.solids()), flush=True)
    assert len(part.solids()) == 1 and part.is_valid
    part.label = n
    part.color = Color(0.18, 0.21, 0.23)
    export_step(part, out / (n + ".step"))
    shape = import_step(out / (n + ".step"))
    assert shape.is_valid
    vs, fs = shape.tessellate(0.05, 0.15)
    changed[n + " v"] = np.array([tuple(v) for v in vs], dtype="f")
    changed[n + " f"] = np.array(fs, dtype="i")
np.savez_compressed(HERE / "liners.npz", **changed)
