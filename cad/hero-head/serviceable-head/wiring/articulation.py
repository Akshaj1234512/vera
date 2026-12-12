"""Build quasi-static service loops using a fixed physical length across the sweep."""

from validate import *


def write_routes():
    fixed = fields()
    for n, ctrl in routes.items():
        if motors[n]["mount"] == "Head chassis":
            field_add(fixed, curve(ctrl), radius(n))
    add_bracket(fixed)
    grid = np.load(cache / "sweep.npz")
    all_ctrl = {}
    for n, length_target in [
        ("Lower lip", 94.0),
        ("Gaze pitch L", 98.0),
        ("Gaze pitch R", 98.0),
    ]:
        group = motors[n]["mount"]
        ctrl = routes[n]
        full = np.bitwise_or.reduce([grid[k] for k in grid.files if k != group])
        for m, key in enumerate(np.linspace(0, 1, 5)):
            pose = state(key)
            T = pose[group]
            vox = ix(at(T, ctrl[0])).round().astype(int)
            region = tuple(
                slice(max(0, c - 28), min(s, c + 28)) for c, s in zip(vox, shape)
            )
            mask = full.copy()
            for part in spec["groups"][group]:
                draw(mask, raw[part + " v"] @ T[:3, :3].T + T[:3, 3], raw[part + " f"])
            f = fixed.copy()
            f[region] = distance_transform_edt(mask[region] == 0) * pitch
            for other, c in routes.items():
                if n != other:
                    field_add(f, curve(c), radius(other))
            attempt = flex(n, ctrl, pose)
            if n == "Lower lip":
                # Exit towards the nose, then rise medial to the yaw adapter and its actuating horn.
                attempt[2:8, 0] -= np.array([1.0, 2.3, 3.6, 4.6, 4.6, 3.6]) * key
                attempt[2:8, 2] += np.array([1, 1.8, 2.4, 3.9, 3.9, 2.2]) * key
                attempt[10:21, 0] += np.sin(np.linspace(0, np.pi, 11)) * 9.0
            else:
                attempt[9:22, 0] += np.sin(np.linspace(0, np.pi, 13)) * (
                    9 if n.endswith("L") else -9
                )
            if n == "Lower lip" and m:
                last = state((m - 1) / 4)
                attempt = (
                    np.array(all_ctrl[n][-1])
                    + flex(n, ctrl, pose)
                    - flex(n, ctrl, last)
                )
            for i in range(3):
                attempt = solve(f, n, attempt, length_target)
            pts = curve(attempt)
            print(
                n,
                key,
                "bend",
                round(bend(pts).min(), 2),
                "length",
                round(length(pts), 2),
                "clear",
                round(lookup(f, pts)[10:-10].min(), 2),
                flush=True,
            )
            all_ctrl.setdefault(n, []).append(attempt.round(5).tolist())
    (HERE / "flex.json").write_text(json.dumps(all_ctrl, indent=1))


if __name__ == "__main__":
    write_routes()
