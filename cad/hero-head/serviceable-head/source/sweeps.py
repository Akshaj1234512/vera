"""Continuous triangle tests on the complete, stripped mechanical carrier."""

import ctypes as C
import sys, subprocess, tempfile
import numpy as np
import json
from pathlib import Path
from datum import case, fixture, mesh, ref, repo, spec

sys.path.insert(0, str(ref / "source"))

cpp = repo / "source" / "stroke.cpp"
library = Path(tempfile.gettempdir()) / "vera-service-stroke.dylib"
if not library.exists() or library.stat().st_mtime < cpp.stat().st_mtime:
    subprocess.run(
        ["c++", "-std=c++17", "-O3", "-fPIC", "-shared", str(cpp), "-o", str(library)],
        check=True,
    )
stroke = C.CDLL(str(library)).stroke
pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
stroke.argtypes = [pointer, C.c_int, pointer, C.c_int, pointer]
stroke.restype = C.c_double
groups = {n: g for g, ns in spec["groups"].items() for n in ns}
new = np.load(repo / "review/mounts.npz")
data = {
    n: (
        (new if n + " v" in new else mesh)[n + " v"].astype(float),
        (new if n + " f" in new else mesh)[n + " f"],
    )
    for n in groups
}


class Body:
    def __init__(self, tri):
        self.tri = np.ascontiguousarray(tri, dtype=float)
        self.low = self.tri.min(1)
        self.high = self.tri.max(1)
        self.lo = self.low.min(0)
        self.hi = self.high.max(0)

    def pose(self, m):
        return Body(self.tri @ m[:3, :3].T + m[:3, 3])

    def offset(self, p):
        return Body(self.tri + p)

    def region(self, low, high):
        return self.tri[((self.low <= high) & (self.high >= low)).all(1)]

    def contact(self, target, delta):
        d = np.ascontiguousarray(delta, dtype=float)
        neg = np.minimum(0, d)
        pos = np.maximum(0, d)
        low = self.lo + neg
        high = self.hi + pos
        if np.any(low > target.hi) or np.any(high < target.lo):
            return None
        a = self.region(target.lo - pos, target.hi - neg)
        if not len(a):
            return None
        b = target.region(low, high)
        if not len(b):
            return None
        answer = stroke(a, len(a), b, len(b), d)
        return answer if answer <= 1 else None


parts = {n: Body(v[f]) for n, (v, f) in data.items() if len(f)}


def frame(n):
    return any(
        w in n
        for w in [
            "rib ",
            "backbone",
            "journal",
            "guide bushing",
            "reaction support",
            "stator",
            "OEM output spline",
            "Jaw cradle",
            "yaw cradle",
            "tab screw",
        ]
    )


def fixed_group(n):
    return (
        spec["motors"][n.split(" - ")[0]]["mount"]
        if n.endswith("output spline")
        else groups[n]
    )


def service(name):
    m = spec["motors"][name]
    u = np.array(m["axis"])
    if name == "Upper lip":
        u = -u
    targets = [case(name), name + " - OEM output spline"]
    retained = {
        n: b
        for n, b in parts.items()
        if frame(n)
        and fixed_group(n) == m["mount"]
        and n not in targets
        and not n.startswith(name + " - tab screw")
    }
    if name.startswith("Gaze pitch"):
        for suffix in ["pinned horn adapter", "OEM FS-X horn", "OEM horn retainer"]:
            n = m["mount"] + " - " + suffix
            retained[n] = parts[n]
    trace = [140.0 * u]
    if name.startswith("Gaze yaw"):
        trace = [16.0 * u, np.array([130 if name.endswith("L") else -130, 0.0, 0.0])]
    if name == "Jaw":
        trace = [1.0 * u, np.array([0.0, 0.8, 0.0]), 140.0 * u]
    hits = {}
    for sign in [-1, 1]:
        label = name + " - tab screw " + str(sign)
        cap = parts[label].tri.reshape(-1, 3)
        top = cap[(cap @ u) > (cap @ u).max() - 0.001]
        p = (top.max(0) + top.min(0)) / 2
        from scipy.spatial import ConvexHull

        start = fixture(name)[1][:, 0]
        other = np.cross(start, u)
        angles = np.arange(48) * 2 * np.pi / 48
        points = p + 1.52 * (
            start[None, :] * np.cos(angles)[:, None]
            + other[None, :] * np.sin(angles)[:, None]
        )
        if name.startswith("Gaze yaw") and sign == 1:
            drum = (points - p) * 4.5 / 1.52 + p
            pts = np.vstack([points + 0.03 * u, points + 32 * u])
        else:
            pts = np.vstack([points + 0.03 * u, points + 160 * u])
        driver = Body(pts[ConvexHull(pts).simplices])
        drivers = [driver]
        if name.startswith("Gaze yaw") and sign == 1:
            pts = np.vstack([drum + 32 * u, drum + 47 * u])
            drivers.append(Body(pts[ConvexHull(pts).simplices]))
        for n, target in {**retained, **{k: parts[k] for k in targets}}.items():
            own_rib = fixture(name)[2][0 if sign == -1 else 1]
            # Exclude only the tapped mating bore as the screw threads out.
            if (
                n != own_rib
                and parts[label].offset(0.01 * u).contact(target, 15.99 * u) is not None
            ):
                hits["screw " + str(sign) + " vs " + n] = True
            if name.startswith("Gaze yaw") and sign == 1:
                if (
                    parts[label]
                    .offset(16 * u)
                    .contact(target, [100 if name.endswith("L") else -100, 0, 0])
                    is not None
                ):
                    hits["screw lateral " + str(sign) + " vs " + n] = True
            elif parts[label].offset(16 * u).contact(target, 144 * u) is not None:
                hits["screw long " + str(sign) + " vs " + n] = True
            for probe in drivers:
                if probe.contact(target, 16 * u) is not None:
                    hits["tool " + str(sign) + " vs " + n] = True
                if (
                    name.startswith("Gaze yaw")
                    and sign == 1
                    and probe.offset(16 * u).contact(
                        target, [100 if name.endswith("L") else -100, 0, 0]
                    )
                    is not None
                ):
                    hits["tool lateral " + str(sign) + " vs " + n] = True
    offset = np.zeros(3)
    for k, d in enumerate(trace):
        for target in targets:
            # Start 0.01 mm off the seating plane to exclude intended bearing contact.
            start = offset + (0.01 * u if k == 0 else 0.0)
            b = parts[target].offset(start)
            for n, obstacle in retained.items():
                v = b.contact(obstacle, d + offset - start)
                if v is not None:
                    hits[str(k) + " " + target + " vs " + n] = round(
                        v * np.linalg.norm(d), 3
                    )
        offset += d
    return dict(
        tool_axis=u.tolist(),
        tool_length_mm=[160, 47 if name.startswith("Gaze yaw") else 160],
        displacements_mm=[v.tolist() for v in trace],
        kept_parts=sorted(retained),
        interference=hits,
    )


def mounting():
    report = {n: service(n) for n in spec["motors"]}
    for n, r in report.items():
        print(n, r["interference"], flush=True)
    (repo / "review/service-paths.json").write_text(json.dumps(report, indent=2))
    assert all(not row["interference"] for row in report.values())


if __name__ == "__main__":
    mounting()
