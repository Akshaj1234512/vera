"""Reimported hardware clearance screen and rear disconnect operation."""

from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray


class Body:
    def __init__(self, v, f):
        # Collapsed seam triangles give VTK's orientation solver a singular basis.
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        f = f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-9]
        self.v, self.f = v, f
        self.bb = (v.min(0), v.max(0))
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(v, deep=True))
        cells = vtk.vtkCellArray()
        cells.SetData(
            numpy_to_vtkIdTypeArray(
                np.arange(0, 3 * len(f) + 1, 3, dtype=np.int64), deep=True
            ),
            numpy_to_vtkIdTypeArray(f.astype(np.int64).ravel(), deep=True),
        )
        self.poly = vtk.vtkPolyData()
        self.poly.SetPoints(points)
        self.poly.SetPolys(cells)

    def translate(self, v):
        return Body(self.v + v, self.f)


def tube(a, b, r):
    u = np.asarray(b) - a
    u = u / np.linalg.norm(u)
    q = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.8 else [1.0, 0.0, 0.0])
    q /= np.linalg.norm(q)
    w = np.cross(u, q)
    t = np.arange(40) * 2 * np.pi / 40
    offset = r * (np.cos(t)[:, None] * q + np.sin(t)[:, None] * w)
    v = np.vstack((a + offset, b + offset, a, b))
    f = []
    for i in range(40):
        j = (i + 1) % 40
        f.extend(
            [(i, j, j + 40), (i, j + 40, i + 40), (80, j, i), (81, i + 40, j + 40)]
        )
    return Body(v, np.array(f))


def crosses(a, b):
    col = vtk.vtkCollisionDetectionFilter()
    col.SetInputData(0, a.poly)
    col.SetInputData(1, b.poly)
    for i in [0, 1]:
        col.SetMatrix(i, vtk.vtkMatrix4x4())
    col.SetCollisionModeToFirstContact()
    col.Update()
    return col.GetNumberOfContacts() > 0


def intersects(a, b):
    return np.all(a[1] >= b[0]) and np.all(b[1] >= a[0])


raw = np.load(HERE.parent / "review/assembly.npz")
shapes = {
    k[:-2]: Body(raw[k], raw[k[:-2] + " f"])
    for k in raw.files
    if k.endswith(" v") and raw[k].size
}
new = list(json.loads((HERE / "manifest.json").read_text()))


def conflicts(s, exclude):
    return [
        n
        for n, b in shapes.items()
        if n not in exclude and intersects(s.bb, b.bb) and crosses(s, b)
    ]


result = {}
for n in new:
    result[n] = conflicts(shapes[n], {n})
    if result[n]:
        print(n, result[n], flush=True)
card = {n for n in new if n.endswith("socket") or n == "Servo terminal card"}
fasteners = {n for n in new if "M2 screw" in n}
data = {}
for dist in [1, 2, 3, 4, 5, 6]:
    hits = {
        n: conflicts(shapes[n].translate([0.0, dist, 0.0]), card | fasteners)
        for n in card
    }
    data[str(dist)] = {n: x for n, x in hits.items() if x}
    print("pull", dist, data[str(dist)], flush=True)
screws = {}
for sg in (-1, 1):
    screws[str(sg)] = conflicts(
        tube(np.array([7.5 * sg, 59.75, 20.0]), np.array([7.5 * sg, 195.0, 20.0]), 1.5),
        fasteners,
    )
print("drivers", screws)
(HERE / "hardware-check.json").write_text(
    json.dumps(
        dict(contacts=result, card_withdrawal=data, driver_obstructions=screws),
        indent=2,
    )
)

assert all(not item for item in data.values())
assert all(
    set(contacts) <= set(new) for contacts in result.values()
), "New contact with a chassis component"
assert all(
    set(v)
    <= {
        "Chassis_liner_L2",
        "Chassis_liner_R2",
        "Rear_upper_guard_L",
        "Rear_upper_guard_R",
    }
    for v in screws.values()
)
