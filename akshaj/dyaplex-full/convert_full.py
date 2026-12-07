"""Convert every downloaded pair (all labels/splits) to streams with Rishabh's convert() + prepare_stream(),
in parallel. Writes data/<label>/<split>/streams.json per label/split. Resumable (skips existing stream.npz)."""
import json, sys, collections
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
ROOT = Path("/data/akshaj/dyaplex-full/data")


def complete(f):
    return (f / "audio-16k.wav").is_file() and (f / "smplh_body_pose.npy").is_file() and (f / "smplh_is_valid.npy").is_file()


def work(args):
    folder, pair = args
    from speech_ai.seamless import convert
    from speech_ai.gr_data import prepare_stream
    a, b = (folder / x for x in pair)
    rows = []
    for agent, partner in ((a, b), (b, a)):
        try:
            if not (agent / "stream.npz").is_file():
                stats = convert(agent)
                prepare_stream(partner / "audio-16k.wav", agent / "audio-16k.wav", False, agent / "teacher.npz", None, agent / "stream.npz")
            else:
                stats = {}
        except Exception as e:                                # noqa: BLE001
            print(f"skip {agent.name}: {e}", flush=True); continue
        inter = agent.name.rsplit("_", 1)[0]
        rows.append({"stream": f"{agent.name}/stream.npz", "agent": agent.name, "partner": partner.name,
                     "interaction": inter, "session": inter.rsplit("_", 1)[0], **{k: v for k, v in stats.items() if isinstance(v, (int, float, str))}})
    return str(folder), rows


if __name__ == "__main__":
    jobs = []
    for folder in sorted(p for p in ROOT.glob("*/*") if p.is_dir()):
        by = collections.defaultdict(list)
        for p in folder.iterdir():
            if p.is_dir() and complete(p): by[p.name.rsplit("_", 1)[0]].append(p.name)
        jobs += [(folder, sorted(v)) for v in by.values() if len(v) == 2]
    print(len(jobs), "pairs to convert", flush=True)
    out = collections.defaultdict(list)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 64) as ex:
        for i, (folder, rows) in enumerate(ex.map(work, jobs, chunksize=8), 1):
            out[folder] += rows
            if i % 1000 == 0: print(f"{i}/{len(jobs)} pairs", flush=True)
    for folder, rows in out.items():
        label, split = Path(folder).parts[-2:]
        (Path(folder) / "streams.json").write_text(json.dumps({"label": label, "split": split,
            "license": "CC-BY-NC 4.0 (Seamless Interaction)", "streams": rows}, indent=1))
        print(f"{label}/{split}: {len(rows)} streams", flush=True)
