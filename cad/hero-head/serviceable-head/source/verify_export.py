"""Read the delivered assembly back, checking signed labels and changed bodies."""

import numpy as np
import json
from datum import ref, repo, spec
from assemble import key
from build123d import import_step
from collections import Counter
import sys

sys.path.insert(0, str(ref / "source"))
from poses import frames, at


def verify():
    s = json.loads((repo / "mechanisms.json").read_text())
    changes = json.loads((repo / "changes.json").read_text())
    assert len(s["motors"]) == 13 and len(s["joints"]) == 46
    assert s["motors"] == spec["motors"] and s["joints"] == spec["joints"]
    expected = {key(n): n for ns in s["groups"].values() for n in ns}
    assert len(expected) == sum(map(len, s["groups"].values()))
    result = import_step(repo / "Serviceable hero head.step")
    groups = {key(g.label): g for g in result.children}
    assert set(groups) == set(map(key, s["groups"]))
    revised = {**changes["replaced"], **changes["added"]}
    checks = {}
    vertices = np.load(repo / "review/assembly.npz")
    for g, items in s["groups"].items():
        actual = groups[key(g)].children
        assert Counter(key(b.label) for b in actual) == Counter(
            key(n) for n in items
        ), g
        for b in actual:
            n = expected[key(b.label)]
            if n not in revised:
                continue
            bounds = b.bounding_box()
            v = vertices[n + " v"]
            discrepancy = max(
                np.abs(v.min(0) - tuple(bounds.min)).max(),
                np.abs(v.max(0) - tuple(bounds.max)).max(),
            )
            children = b.solids()
            checks[n] = dict(
                valid=b.is_valid,
                solids=len(children),
                mesh_bounds_error_mm=float(discrepancy),
            )
    assert set(revised) == set(checks)
    sweep = {}
    for tag in list(s["motors"]) + ["All"]:
        worst = 0.0
        for t in np.linspace(0, 1, 41):
            levels = {
                j["name"]: np.interp(t, [0, 1], j["limits"])
                for j in s["joints"]
                if j["name"] in s["motors"] and tag in ("All", j["name"])
            }
            values = frames(s, levels)
            for j in s["joints"]:
                a = values[j["parent"]]
                b = values[j["child"]]
                p = j["center"]
                delta = at(b, p) - at(a, p)
                if j["linear"]:
                    axis = a[:3, :3] @ j["axis"]
                    delta -= axis * (axis @ delta)
                worst = max(worst, float(np.linalg.norm(delta)))
        sweep[tag] = worst
    data = dict(
        components=len(expected),
        groups=len(groups),
        joints=len(s["joints"]),
        servo_inputs=len(s["motors"]),
        verified_changed_parts=checks,
        joint_errors_mm=sweep,
    )
    (repo / "review/step-reimport.json").write_text(json.dumps(data, indent=2))
    print(
        "Verified",
        len(expected),
        "components",
        len(groups),
        "groups",
        len(revised),
        "changes",
        flush=True,
    )
    failures = {
        n: r
        for n, r in checks.items()
        if not r["valid"] or not r["solids"] or r["mesh_bounds_error_mm"] > 0.3
    }
    print("Body warnings", failures, flush=True)
    assert not failures and max(sweep.values()) < 0.001


if __name__ == "__main__":
    verify()
