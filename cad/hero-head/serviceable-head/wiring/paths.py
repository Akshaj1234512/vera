"""Find flexible cable centrelines with cubic bends and a straight approach to each plug."""

from geometry import *
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
from scipy.optimize import minimize

codes = {
    "Gaze pitch L": (13.5, 30),
    "Gaze pitch R": (-13.5, 30),
    "Lower lip": (27, 10),
    "Gaze yaw L": (18, 10),
    "Gaze yaw R": (-27, 10),
    "Upper lip": (-18, 10),
    "Corner L": (9, 10),
    "Corner R": (-9, 10),
    "Blink L": (22.5, 30),
    "Blink R": (-22.5, 30),
    "Brow L": (4.5, 30),
    "Brow R": (-4.5, 30),
    "Jaw": (0, 10),
}


def radius(n):
    return 1.1 if n == "Jaw" else 0.9


def spline(ctrl):
    return BSpline(
        np.r_[0.0, 0.0, 0.0, np.linspace(0, 1, len(ctrl) - 2), 1.0, 1.0, 1.0],
        np.asarray(ctrl),
        3,
    )


def curve(ctrl, spacing=0.3):
    steps = int(np.ceil(np.linalg.norm(np.diff(ctrl, axis=0), axis=1).sum() / spacing))
    t = np.linspace(0, 1, steps + 1)
    return spline(ctrl)(t)


def bend(points):
    a = np.diff(points, axis=0)
    b = np.linalg.norm(a, axis=1)
    c = np.linalg.norm(np.cross(a[:-1], a[1:]), axis=1)
    return (b[1:] * b[:-1] * np.linalg.norm(a[:-1] + a[1:], axis=1)) / (
        2 * np.maximum(c, 1e-12)
    )


def field_add(f, pts, r):
    lo = np.maximum(0, np.floor(ix(pts.min(0) - r - 5)).astype(int))
    hi = np.minimum(shape, np.ceil(ix(pts.max(0) + r + 5)).astype(int))
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub = f[region]
    d = (
        cKDTree(pts)
        .query(
            pos(np.indices(sub.shape).reshape(3, -1).T + lo), distance_upper_bound=r + 5
        )[0]
        .reshape(sub.shape)
    )
    f[region] = np.minimum(sub, d - r)


def trace(f, start, end):
    cost = np.maximum(0.0, 4.8 - f) ** 2 * 0.29 + np.maximum(0, 2.1 - f) ** 2 * 95.0
    cost = np.ascontiguousarray(cost, dtype="f")

    def idx(p):
        return int(np.ravel_multi_index(tuple(np.round(ix(p)).astype(int)), shape))

    out = np.empty(2000, dtype="i")
    k = native.search(ptr(cost), *shape, idx(start), idx(end), ptr(out), len(out))
    assert k > 0
    return np.vstack(
        [start, pos(np.array(np.unravel_index(out[k - 1 : 0 : -1], shape)).T), end]
    )


def controls(f, n):
    x, z = codes[n]
    p, u = next((p, u) for tag, p, u in outlets(n) if tag == "OEM end")
    q = np.array([x, 48.0, z])
    enddir = np.array([0.0, 1.0, 0.0])
    path = trace(f, p + u * 3.5, q - enddir * 6.0)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    line = np.arange(3.5, dist[-1] - 2.0, 3.5)
    samples = np.array([np.interp(line, dist, a) for a in path.T]).T
    return np.vstack(
        [p, p + u * 1.4, p + u * 3.5, samples, q - enddir * 6.0, q - enddir * 2.5, q]
    )


def solve(f, n, ctrl, length_target=None):
    # Smooth the inner points subject to the swept-volume clearance and bend penalties.
    lock = 7 if length_target and n.startswith("Gaze pitch") else 2
    count = len(ctrl)
    B = spline(np.eye(count))(np.linspace(0, 1, 5 * count))
    old = ctrl.copy()
    d = radius(n) + 1.15

    def objective(x):
        ctrl[lock:-2] = x.reshape(-1, 3)
        p = B @ ctrl
        v = p[1:] - p[:-1]
        L = np.linalg.norm(v, axis=1).clip(0.05, None)
        u = v / L[:, None]
        turn = np.diff(u, axis=0)
        angle = np.linalg.norm(turn, axis=1).clip(1e-7, None)
        bend_target = np.where(np.arange(len(angle)) < 13, 3.0, 6.8)
        excessive = np.maximum(0.0, angle - (L[1:] + L[:-1]) / (2 * bend_target))
        value = (
            0.07 * L.sum()
            + 0.5 * (L**2).sum()
            + 22 * (angle**2).sum()
            + 200 * (excessive**2).sum()
        )
        gt = turn * (44 + 400 * excessive / angle)[:, None]
        gu = np.zeros_like(u)
        gu[1:] += gt
        gu[:-1] -= gt
        gl = 0.07 + L
        if length_target:
            delta = L.sum() - length_target
            value += 520 * delta**2
            gl += 1040 * delta
        gl[1:] -= 200 * excessive / bend_target
        gl[:-1] -= 200 * excessive / bend_target
        gv = gl[:, None] * u + (gu - u * np.sum(u * gu, axis=1)[:, None]) / L[:, None]
        g = np.zeros_like(p)
        g[1:] += gv
        g[:-1] -= gv
        distances = lookup(f, p)
        deficits = np.maximum(0.0, d - distances)
        deficits[:4] = 0
        near = deficits > 0
        if near.any():
            grad = np.array(
                [
                    (lookup(f, p[near] + a) - lookup(f, p[near] - a)) / 0.4
                    for a in np.eye(3) * 0.2
                ]
            ).T
            g[near] -= 42 * deficits[near, None] * grad
            value += 21 * (deficits**2).sum()
        dc = ctrl - old
        value += 0.045 * (dc**2).sum()
        return value, (B.T @ g + 0.09 * dc)[lock:-2].ravel()

    result = minimize(
        objective,
        ctrl[lock:-2].ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 130},
    )
    ctrl[lock:-2] = result.x.reshape(-1, 3)
    return ctrl


def add_bracket(f):
    # Rear cap rail and support, with a clear approach to all 13 wire ferrules.
    for a, b in [((-31, 49, 5), (31, 60, 35)), ((-3, 34, 17), (3, 52, 22))]:
        lo = np.floor(ix(a)).astype(int)
        hi = np.ceil(ix(b)).astype(int)
        r = tuple(slice(l, h) for l, h in zip(lo, hi))
        mask = np.ones(shape, dtype="u1")
        mask[r] = 0
        f[:] = np.minimum(f, distance_transform_edt(mask) * pitch)


def route():
    field = fields()
    add_bracket(field)
    routes = {}
    for n in codes:
        f = field.copy()

        if motors[n]["mount"] != "Head chassis":
            local = fields(motors[n]["mount"])
            vox = ix(next(outlets(n))[1]).round().astype(int)
            region = tuple(slice(c - 17, c + 17) for c in vox)
            f[region] = local[region]
        if n.startswith("Brow"):
            _, p, u = next(outlets(n))
            sg = 1 if n.endswith("L") else -1
            controls_brow = [
                [1.16, -34.8, 30.6],
                [1.16, -35.6, 28.8],
                [1.4, -35.5, 25.7],
                [2.6, -34.4, 22.1],
                [2.8, -32.0, 22],
                [2.8, -29.0, 22],
                [2.8, -26.0, 22],
                [3.0, -19.0, 22.5],
                [4, -11.0, 24],
                [4, -3.0, 25],
                [4, 6.0, 26],
                [6.5, 14.0, 27],
                [7.5, 22.0, 28],
                [7.5, 31.0, 29],
                [5.5, 40.0, 30],
                [4.5, 45.5, 30],
                [4.5, 48.0, 30],
            ]
            ctrl = np.vstack([p, p + 0.85 * u, np.array(controls_brow) * [sg, 1, 1]])
        else:
            ctrl = solve(f, n, controls(f, n))
        if n == "Corner R":
            ctrl[2] = (ctrl[1] + ctrl[2]) * 0.5
            ctrl[3] = (ctrl[2] + ctrl[4]) * 0.5
        pts = curve(ctrl)
        routes[n] = ctrl.round(5).tolist()
        print(
            n,
            "bend",
            round(bend(pts).min(), 2),
            "clear",
            round(lookup(f, pts)[11:-9].min(), 2),
            "length",
            round(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum(), 1),
            "ctrl",
            len(ctrl),
            flush=True,
        )
        field_add(field, pts, radius(n))
    (HERE / "routes.json").write_text(json.dumps(routes, indent=2))


if __name__ == "__main__":
    route()
