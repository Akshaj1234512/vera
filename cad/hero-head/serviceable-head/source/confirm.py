"""Check B-rep seating and carriage withdrawal after STEP serialization."""

import numpy as np
import json
from datum import case, fixture, ref, repo, spec
from build123d import import_step, Location


def part(n):
    for d in [repo / "parts", ref / "interfaces", ref / "parts"]:
        path = d / (n + ".step")
        if path.exists():
            return import_step(path)
    if ref == repo:
        global stock
        if not stock:
            stock = {
                b.label.replace(" ", "_"): b
                for g in import_step(repo / "Serviceable hero head.step").children
                for b in g.children
            }
        return stock[n.replace(" ", "_")]
    raise KeyError(n)


stock = {}


def common(a, b):
    overlap = a.intersect(b)
    return sum(abs(v.volume) for v in overlap.solids()) if overlap is not None else 0.0


def validate():
    report = {}
    for name, config in spec["motors"].items():
        eye = name.startswith("Blink")
        origin, r, labels = fixture(name)
        a = part(case(name))
        direction = np.array(config["axis"]) * (-1 if name == "Upper lip" else 1)
        for i, n in enumerate(labels):
            b = part(n)
            assert b.is_valid and len(b.solids()) == 1, n
            row = {
                "seat_overlap_mm3": round(common(a, b), 6),
                "seat_gap_mm": round(b.distance_to(a), 6),
            }
            for d in (1.0, 4.0, 10.0, 15.0):
                shift = d * direction
                if name == "Jaw" and d > 1:
                    shift[1] += 0.8
                c = a.moved(Location(tuple(shift)))
                row[str(d) + " mm clearance"] = round(b.distance_to(c), 5)
                if row[str(d) + " mm clearance"] < 0.01:
                    row[str(d) + " mm overlap"] = round(common(c, b), 6)
            if eye and i == 1:
                row["journal_screw_overlap_mm3"] = round(
                    common(
                        part(name + " - tab screw 1"),
                        part(name + " - fixed shutter journal"),
                    ),
                    6,
                )
            report[n] = row
            print(n, row, flush=True)
    (repo / "review/boss-checks.json").write_text(json.dumps(report, indent=2))
    assert all(
        r["seat_gap_mm"] < 0.01
        and r["seat_overlap_mm3"] < 0.001
        and r.get("journal_screw_overlap_mm3", 0) < 0.001
        and min(v for k, v in r.items() if k.endswith("clearance")) > 0
        for r in report.values()
    )


if __name__ == "__main__":
    validate()
