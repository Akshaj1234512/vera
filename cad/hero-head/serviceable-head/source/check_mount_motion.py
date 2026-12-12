"""Review operating motion against the changed mounting parts across the posed head."""

from sweeps import groups, new, parts
from poses import frames
import numpy as np
import json
from datum import repo, spec

probes = [n[:-2] for n in new.files if n.endswith(" v")]
limits = {j["name"]: j["limits"] for j in spec["joints"] if j["name"] in spec["motors"]}


def sequence():
    yield {}
    for a in (-1, 0, 1):
        for k in (0, 0.25, 0.5, 0.75, 1.0):
            for j in (0, 9, 18):
                yield {
                    key: (a * end if start < 0 else j if key == "Jaw" else k * end)
                    for key, (start, end) in limits.items()
                }


def check():
    crossings = {}
    seen = set()
    bounds = {n: (b.lo, b.hi) for n, b in parts.items()}
    indices = 0
    for i, levels in enumerate(sequence()):
        index = {}

        def body(n):
            matrix = state[groups[n]]
            if np.allclose(matrix, np.eye(4)):
                return parts[n]
            if n not in index:
                index[n] = parts[n].pose(matrix)
            return index[n]

        state = frames(spec, levels)
        for probe in probes:
            a = body(probe)
            for n in parts:
                if n.endswith("flexible three core lead"):
                    continue
                if n == probe or (i > 0 and groups[n] == groups[probe]):
                    continue
                if n in probes and n < probe:
                    continue
                if np.any(a.lo > bounds[n][1] + 28) or np.any(a.hi < bounds[n][0] - 28):
                    continue
                transform = np.linalg.inv(state[groups[probe]]) @ state[groups[n]]
                key = (n, probe, tuple(np.round(transform.ravel(), 6)))
                if key in seen:
                    continue
                seen.add(key)
                b = body(n)
                if np.any(a.lo > b.hi) or np.any(a.hi < b.lo):
                    continue
                if a.contact(b, [0, 0, 0]) is not None:
                    crossings.setdefault((probe, n), []).append(i)
        indices += 1
    summary = [
        dict(probe=a, target=b, samples=t, rigid_together=groups[a] == groups[b])
        for (a, b), t in sorted(crossings.items())
    ]
    (repo / "review/mount-contact.json").write_text(
        json.dumps(dict(samples=indices, parts=summary), indent=2)
    )
    for item in summary:
        if not item["rigid_together"] or all(
            w not in item["target"] for w in ["rib ", "backbone", "stator", "tab screw"]
        ):
            print(item, flush=True)
    assert all(
        item["rigid_together"] for item in summary
    ), "Moving part crossed revised bracket"
    print(
        indices,
        "sample states;",
        len(seen),
        "unique relative checks;",
        len(summary),
        "contacts",
    )


if __name__ == "__main__":
    check()
