"""Export the neutral routed harness, disconnects and removable terminal card."""

from validate import *
from build123d import (
    Solid,
    Face,
    Wire,
    Edge,
    Plane,
    Compound,
    Color,
    import_step,
    export_step,
)
from OCP.Geom import Geom_BSplineCurve
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCP.collections import Array1_gp_Pnt as TColgp_Array1OfPnt
from OCP.collections import (
    Array1_int as TColStd_Array1OfInteger,
    Array1_double as TColStd_Array1OfReal,
)
from OCP.gp import gp_Pnt
from math import pi

parts = HERE / "parts"
parts.mkdir(exist_ok=True)
manifest = {}
mesh_output = {}
details = {}
slate = (0.16, 0.23, 0.29)
copper = (0.72, 0.36, 0.17)
brass = (0.82, 0.65, 0.31)
green = (0.14, 0.39, 0.29)


def box(x, y, z, a, b, c):
    return Solid.make_box(a, b, c, Plane(origin=(x, y, z)))


def post(x, y, z, r, d):
    return Solid.make_cylinder(r, d, Plane(origin=(x, y, z), z_dir=(0, 1, 0)))


def put(n, body, color):
    assert body.is_valid, n
    body.label = n
    body.color = Color(*color)
    export_step(body, parts / (n + ".step"))
    read = import_step(parts / (n + ".step"))
    assert read.is_valid and len(read.solids()) == 1, n
    manifest[n] = "Head chassis"
    v, f = read.tessellate(0.025, 0.15)
    mesh_output[n + " v"] = np.array([tuple(p) for p in v], dtype="f")
    mesh_output[n + " f"] = np.array(f, dtype="i")


def cable(c, r):
    # Preserve the optimized clamped cubic spline exactly, including end tangents.
    points = TColgp_Array1OfPnt(1, len(c))
    mult = TColStd_Array1OfInteger(1, len(c) - 2)
    knots = TColStd_Array1OfReal(1, len(c) - 2)
    for i, p in enumerate(c):
        points.SetValue(i + 1, gp_Pnt(*p))
    for i, t in enumerate(np.linspace(0, 1, len(c) - 2)):
        knots.SetValue(i + 1, t)
        mult.SetValue(i + 1, 4 if i in (0, len(c) - 3) else 1)
    curve = Geom_BSplineCurve(points, knots, mult, 3, False)
    intervals = np.linspace(0, 1, int(np.ceil(len(c) / (3 if len(c) == 25 else 9))) + 1)
    path = Wire(
        [
            Edge(BRepBuilderAPI_MakeEdge(curve, a, b).Edge())
            for a, b in zip(intervals[:-1], intervals[1:])
        ]
    )
    circle = Wire.make_circle(r, Plane(origin=c[0], z_dir=c[1] - c[0]))
    return Solid.sweep(Face(circle), path)


def export_cables():
    ctrls = posed(0.5)
    ctrls["Lower lip"] = posed(0.0)["Lower lip"]
    for n, ctrl in ctrls.items():
        p = curve(ctrl, 0.1)
        r = radius(n)
        body = cable(ctrl, r)
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(body.wrapped, props, 1.0e-7, False, False)
        print(
            "Equivalent length",
            n,
            round(props.Mass() / pi / r**2, 3),
            round(length(p), 3),
            flush=True,
        )
        assert abs(props.Mass() / pi / r**2 - length(p)) < 0.18, n
        put(
            n + " - flexible three core lead",
            body,
            copper if n == "Jaw" else (0.13, 0.33, 0.45),
        )
        details[n] = dict(
            centreline_mm=round(length(p), 3),
            diameter_mm=2 * r,
            connector_x_z=codes[n],
            control_points=ctrl.tolist(),
        )
        print("Routed", n, flush=True)
    (HERE / "lead-schedule.json").write_text(json.dumps(details, indent=1))


def hardware():
    for n, (x, z) in codes.items():
        # Cable-end plug and molded boot. Matching sockets stay with the card.
        plug = box(x - 3.1, 50.5, z - 1.95, 6.2, 3.5, 3.9).fuse(
            post(x, 48, z, 1.48, 2.6)
        )
        pins = [post(x + i * 1.5, 53.8, z, 0.33, 2.15) for i in (-1, 0, 1)]
        put(n + " - three pin plug and boot", plug.fuse(*pins), (0.83, 0.79, 0.67))
        socket = box(x - 3.25, 54, z - 2.1, 6.5, 2.5, 4.2)
        socket = socket.cut(
            *[post(x + i * 1.5, 53.9, z, 0.41, 2.25) for i in (-1, 0, 1)]
        )
        put(n + " - three pin socket", socket, slate)
    for sg in (-1, 1):
        x = sg * 2.8
        sleeve = post(x, -32, 22, 1.99, 5.2).cut(post(x, -32.1, 22, 1.32, 5.4))
        put("Brow feedthrough " + ("R" if sg < 0 else "L"), sleeve, slate)
    board = box(-31, 56.5, 5, 62, 1.6, 30)
    saddle = box(-2.6, 34, 17, 5.2, 18, 6).cut(
        Solid.make_cylinder(3.24, 7, Plane(origin=(0, 34, 16.5)))
    )
    bracket = saddle.fuse(box(-11, 51, 17, 22, 5.5, 6))
    for sg in (-1, 1):
        x = sg * 7.5
        board = board.cut(post(x, 56.4, 20, 1.14, 1.9))
        bracket = bracket.cut(post(x, 50.9, 20, 0.825, 5.8))
        bolt = post(x, 52.1, 20, 1.0, 6.2).fuse(post(x, 58.1, 20, 1.88, 1.6))
        slot = box(x - 0.35, 59.0, 17.9, 0.7, 1.1, 4.2)
        put("Terminal card M2 screw " + ("R" if sg < 0 else "L"), bolt.cut(slot), brass)
    put("Servo terminal card", board, green)
    put("Terminal card conformal saddle", bracket, slate)


if __name__ == "__main__":
    hardware()
    export_cables()
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2))
    np.savez_compressed(HERE / "cables.npz", **mesh_output)
