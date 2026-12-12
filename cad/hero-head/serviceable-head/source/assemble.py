"""Apply the hidden mounting and wiring changes to the original STEP body tree."""

import numpy as np
import json
from datum import mesh, ref, repo, spec
import shutil
from build123d import Compound, import_step, export_step


def key(name):
    # Retain negative signs for paired screws and centerline supports.
    return name.replace(" ", "_")


def load_item(file, name, source=None):
    b = import_step(file)
    b.label = name
    if source is not None and source.color:
        b.color = source.color
    return b


def update_mesh(meshes, b, name):
    v, f = b.tessellate(0.055, 0.13)
    meshes[name + " v"] = np.array([tuple(x) for x in v], dtype=np.float32)
    meshes[name + " f"] = np.asarray(f, dtype=np.int32)


def export_assembly():
    (repo / "groups").mkdir(exist_ok=True)
    print("Loading original assembly", flush=True)
    original = import_step(ref / "Original shutter servo head.step")
    raw = {
        key(g.label): {key(b.label): b for b in g.children} for g in original.children
    }
    original_names = {n: g for g, ns in spec["groups"].items() for n in ns}
    assert len(original_names) == 513
    for g, ns in spec["groups"].items():
        assert set(raw[key(g)]) == set(map(key, ns)), g
    print("Original assembly read", flush=True)
    wire = repo / "wiring"
    replacements = {
        p.stem: p for p in (repo / "parts").glob("*.step") if p.stem in original_names
    }
    added = json.loads((wire / "manifest.json").read_text())
    for p in (wire / "replacements").glob("*.step"):
        assert p.stem in original_names
        shutil.copyfile(p, repo / "parts" / p.name)
        replacements[p.stem] = repo / "parts" / p.name
    for n, g in added.items():
        assert n not in original_names and g in spec["groups"]
        shutil.copyfile(wire / "parts" / (n + ".step"), repo / "parts" / (n + ".step"))
        spec["groups"][g].append(n)
    updated = {original_names[n] for n in replacements} | set(added.values())
    groups = []
    meshes = dict(mesh)
    harness = dict(np.load(wire / "cables.npz"))
    for g, ns in spec["groups"].items():
        children = []
        for n in ns:
            old = raw[key(g)].get(key(n))
            if n in replacements or n in added:
                b = load_item(repo / "parts" / (n + ".step"), n, old)
                if n in added:
                    for suffix in (" v", " f"):
                        meshes[n + suffix] = harness[n + suffix]
                else:
                    update_mesh(meshes, b, n)
            else:
                b = old
                b.label = n
            children.append(b)
        item = Compound(children=children, label=g)
        if g in updated:
            export_step(item, repo / "groups" / (g + ".step"))
            print("Saved", g, "with", len(children), "components", flush=True)
        groups.append(item)
    manifest = dict(
        replaced={n: original_names[n] for n in sorted(replacements)},
        added=added,
        changed_groups=sorted(updated),
    )
    (repo / "changes.json").write_text(json.dumps(manifest, indent=2))
    (repo / "mechanisms.json").write_text(json.dumps(spec, indent=2))
    np.savez_compressed(repo / "review/assembly.npz", **meshes)
    export_step(
        Compound(children=groups, label="VERA serviceable facial mechanisms"),
        repo / "Serviceable hero head.step",
    )
    print("Saved assembled STEP", flush=True)


if __name__ == "__main__":
    export_assembly()
