from paths import *
from scipy.optimize import brentq

routes = {
    n: np.array(ctrl)
    for n, ctrl in json.loads((HERE / "routes.json").read_text()).items()
}


def length(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def flex(n, ctrl, state):
    m = state[motors[n]["mount"]]
    if np.allclose(m, np.eye(4)):
        return ctrl
    v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ctrl, axis=0), axis=1))]
    blend = np.clip((v - 7) / 28, 0, 1)
    blend = 1 - blend * blend * (3 - 2 * blend)
    return ctrl + blend[:, None] * (ctrl @ m[:3, :3].T + m[:3, 3] - ctrl)


def check(ctrls, transforms):
    # A 4 mm search radius suffices for a 0.9–1.1 mm outer radius incl. clearance.
    rows = {}
    lead = {n: curve(ctrl, 0.15) for n, ctrl in ctrls.items()}
    for n, p in lead.items():
        d = np.full(len(p), 16.0, dtype="d")
        closest = np.full(len(p), -1, dtype="i")
        lo = p.min(0) - 4
        hi = p.max(0) + 4
        p = np.ascontiguousarray(p, dtype="d")
        for i, (name, (v, f, g)) in enumerate(mesh.items()):
            m = transforms[g]
            verts = (
                v
                if g == "Head chassis"
                else np.ascontiguousarray(v @ m[:3, :3].T + m[:3, 3])
            )
            if (verts.min(0) > hi).any() or (verts.max(0) < lo).any():
                continue
            skip = (
                np.searchsorted(
                    np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)), 2.0
                )
                + 1
                if name == stator(n)
                else 0
            )
            native.check(
                ptr(verts),
                ptr(f),
                len(f),
                ptr(p[skip:]),
                int(len(p) - skip),
                ptr(d[skip:]),
                ptr(closest[skip:]),
                i,
            )
        i = int(np.argmin(d))
        neighbor = list(mesh)[closest[i]] if closest[i] >= 0 else None
        other = min(
            (cKDTree(p).query(b)[0].min() - radius(n) - radius(k), k)
            for k, b in lead.items()
            if k != n
        )
        rows[n] = dict(
            shell_gap_mm=np.sqrt(d[i]) - radius(n),
            part=neighbor,
            at=p[i].tolist(),
            wire_gap_mm=other[0],
            wire=other[1],
            R_mm=bend(p).min(),
            length=length(p),
            max_step=np.linalg.norm(np.diff(p, axis=0), axis=1).max(),
        )
    return rows


mesh = {}


def load():
    for name, g in groups.items():
        v, f = raw[name + " v"], raw[name + " f"]
        if (
            not len(f)
            or (v.min(0) > [52, 74, 52]).any()
            or (v.max(0) < [-52, -46, -55]).any()
        ):
            continue
        mesh[name] = (
            np.ascontiguousarray(v, dtype="d"),
            np.ascontiguousarray(f, dtype="i"),
            g,
        )


def posed(t):
    ctrls = routes.copy()
    for n, arr in json.loads((HERE / "flex.json").read_text()).items():
        k = min(int(4 * t), 3)
        f = t * 4 - k
        a = np.array(arr[k])
        b = np.array(arr[k + 1])
        c = a * (1 - f) + b * f
        if 0 < f < 1:
            target = (1 - f) * length(curve(a, 0.1)) + f * length(curve(b, 0.1))
            # Release the interpolated centreline's small length deficit into a broad free loop.
            p = curve(c, 0.1)
            tangent = np.diff(p, axis=0)
            tangent /= np.linalg.norm(tangent, axis=1)[:, None]
            g = np.zeros_like(p)
            g[:-1] -= tangent
            g[1:] += tangent
            dc = spline(np.eye(len(c)))(np.linspace(0, 1, len(p))).T @ g
            dc[:7] = 0
            dc[-2:] = 0
            dc /= np.linalg.norm(dc)
            delta = brentq(lambda s: length(curve(c + s * dc, 0.1)) - target, 0.0, 10.0)
            c += delta * dc
        ctrls[n] = c
    return ctrls


if __name__ == "__main__":
    load()
    rows = []
    for t in np.linspace(0, 1, 9):
        r = check(posed(t), state(t))
        rows.append(r)
        print("pose", t, flush=True)
        for n, v in r.items():
            if (
                t == 0
                or min(v["shell_gap_mm"], v["wire_gap_mm"]) < 0.35
                or v["R_mm"] < 1.8
            ):
                print(
                    n,
                    round(v["shell_gap_mm"], 2),
                    v["part"],
                    round(v["wire_gap_mm"], 2),
                    v["wire"],
                    round(v["R_mm"], 2),
                    round(v["length"], 2),
                    flush=True,
                )
    for yaw, tilt, jaw, stroke in [
        (0, 0, 0, 0),
        (-15, 11, 18, 0),
        (15, -11, 0, 1),
        (0, 11, 9, 1),
        (0, -11, 9, 0),
    ]:
        controls = posed((yaw + 15) / 30)
        controls["Lower lip"] = posed(jaw / 18)["Lower lip"]
        t = frames(
            spec,
            {
                **{n: axis[n]["limits"][1] * stroke for n in motors},
                "Jaw": jaw,
                "Gaze yaw L": yaw,
                "Gaze yaw R": yaw,
                "Gaze pitch L": tilt,
                "Gaze pitch R": tilt,
            },
        )
        rows.append(check(controls, t))
    (HERE / "checks.json").write_text(json.dumps(rows, indent=1))
    print(
        "Lowest clearance",
        min(v["shell_gap_mm"] for r in rows for v in r.values()),
        min(v["wire_gap_mm"] for r in rows for v in r.values()),
    )
    assert all(
        v["shell_gap_mm"] > 0 and v["wire_gap_mm"] > 0 for r in rows for v in r.values()
    )
