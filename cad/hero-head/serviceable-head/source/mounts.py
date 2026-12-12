"""Rebuild service interfaces, keeping all OEM datums and the original linkage kinematics."""

import numpy as np
import json
from datum import fixture, ref, repo, routes, spec
from build123d import Solid, Plane, import_step, export_step, Color
from itertools import pairwise


def box(origin, r, low, high):
    plane = Plane(
        origin=tuple(origin + r @ np.array(low)),
        x_dir=tuple(r[:, 0]),
        z_dir=tuple(r[:, 2]),
    )
    return Solid.make_box(*np.subtract(high, low), plane)


def cylinder(a, b, r):
    a = np.array(a)
    v = np.subtract(b, a)
    return Solid.make_cylinder(
        r, np.linalg.norm(v), Plane(origin=tuple(a), z_dir=tuple(v))
    )


def strut(points, r):
    segments = [cylinder(a, b, r) for a, b in pairwise(points)]
    elbows = [Solid.make_sphere(r, Plane(origin=tuple(a))) for a in points[1:-1]]
    return segments[0].fuse(*segments[1:], *elbows)


def save(n, body):
    solids = list(body.solids())
    assert len(solids) == 1 and solids[0].is_valid, (
        n,
        [(s.volume, s.is_valid) for s in solids],
    )
    b = solids[0]
    b.label = n
    b.color = Color(*((0.59, 0.65, 0.69) if "screw" in n else (0.37, 0.48, 0.50)))
    export_step(b, repo / "parts" / (n + ".step"))
    v, f = b.tessellate(0.05, 0.12)
    revision[n + " v"] = np.array([tuple(x) for x in v])
    revision[n + " f"] = np.asarray(f)
    print(n, round(b.volume, 2), flush=True)


def reversed_saddles():
    paths = json.loads((repo / "source" / "upper-routes.json").read_text())
    axis = np.array([1, 0, 0])
    for i, (sign, y) in enumerate([(-1, 23.45), (1, -0.05)]):
        point = np.array([-23.60, y, -36.73])

        def barrel(start, end, r):
            return cylinder(point + start * axis, point + end * axis, r)

        boss = barrel(0, 3.4, 2.05)
        path = [point + axis * 2.10, *paths[i]]
        shape = boss.fuse(strut(path, 1.22)).cut(barrel(-0.5, 3.8, 0.66))
        # Bottom relief for withdrawing the narrow gear housing toward -X.
        shape = shape.cut(
            box(np.zeros(3), np.eye(3), [-45, 1.45, -41.4], [-16.7, 21.95, -32.06])
        )
        save("Upper lip - mounting rib " + str(i + 1), shape)
        screw = barrel(-1.06, 2.75, 0.80).fuse(barrel(-2.08, -1.04, 1.48))
        save("Upper lip - tab screw " + str(sign), screw)


def relief(name):
    origin, r, labels = fixture(name)
    for i, label in enumerate(labels):
        ear = 14.3 if name == "Jaw" else 11.75
        face = 3.0 if name == "Jaw" else 1.0
        a = origin + r @ np.array([(-1 if i == 0 else 1) * ear, face, 0])
        axis = r[:, 1]
        boss = cylinder(a - 3.4 * axis, a, 2.05)
        points = [a - 2.1 * axis, *routes[label][1:]]
        b = boss.fuse(strut(points, 1.25 if "yaw cradle" in label else 1.22)).cut(
            cylinder(a - 3.6 * axis, a + 0.7 * axis, 0.66)
        )
        if name == "Jaw":
            # 0.8 mm shift toward the round end after the rear boot clears the shelf.
            tool = box(origin, r, [-12.90, -15, -6.2], [12.67, 3.15, 6.2])
        else:
            tool = box(origin, r, [-10.25, -11.35, -4.65], [10.25, 1.2, 4.65])
        save(label, b.cut(tool))


def clear_journal(name):
    # Journal stay lands in the blink boss. Continue its tap drill to
    # keep the common socket open after the stay and rib are joined.
    origin, r, _ = fixture(name)
    point = origin + r @ np.array([11.75, 1.0, 0.0])
    n = name + " - fixed shutter journal"
    journal = import_step(ref / "parts" / (n + ".step"))
    axis = r[:, 1]
    save(n, journal.cut(cylinder(point - 3.8 * axis, point + 3 * axis, 0.98)))


if __name__ == "__main__":
    revision = {}
    reversed_saddles()
    for eye in ("Blink L", "Blink R"):
        clear_journal(eye)
    for n in spec["motors"]:
        if n != "Upper lip":
            relief(n)
    np.savez_compressed(repo / "review/mounts.npz", **revision)
