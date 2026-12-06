"""Convert already-downloaded Seamless interactions to streams in parallel (32 processes).

Uses Rishabh's convert() + prepare_stream() unchanged; keeps interactions whose BOTH
participants have complete downloads (features + 16 kHz audio). Writes data/train/streams.json.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
OUT = Path(__file__).parent / "data" / "train"


def complete(folder: Path) -> bool:
    return ((folder / "audio-16k.wav").is_file() and (folder / "smplh_body_pose.npy").is_file()
            and (folder / "smplh_is_valid.npy").is_file())


def work(pair):
    from speech_ai.seamless import convert
    from speech_ai.gr_data import prepare_stream
    a, b = (OUT / x for x in pair)
    rows = []
    for agent, partner in ((a, b), (b, a)):
        try:
            stats = convert(agent)
            report = prepare_stream(partner / "audio-16k.wav", agent / "audio-16k.wav", False,
                                    agent / "teacher.npz", None, agent / "stream.npz")
        except Exception as error:                     # noqa: BLE001 - skip bad participants
            print(f"skip {agent.name}: {error}", flush=True)
            continue
        interaction = agent.name.rsplit("_", 1)[0]
        rows.append({"stream": f"{agent.name}/stream.npz", "agent": agent.name, "partner": partner.name,
                     "interaction": interaction, "session": interaction.rsplit("_", 1)[0],
                     "teacher_coverage": report["teacher"]["coverage"], **stats})
    return rows


def main():
    folders = {p.name: p for p in OUT.glob("V00_*") if complete(p)}
    by = {}
    for name in folders:
        by.setdefault(name.rsplit("_", 1)[0], []).append(name)
    pairs = [sorted(v) for v in by.values() if len(v) == 2]
    print(f"{len(folders)} complete participants, {len(pairs)} complete interactions", flush=True)
    rows = []
    with ProcessPoolExecutor(32) as pool:
        for i, r in enumerate(pool.map(work, pairs)):
            rows.extend(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(pairs)}", flush=True)
    (OUT / "streams.json").write_text(json.dumps({"label": "naturalistic", "split": "train",
                                                  "license": "CC-BY-NC 4.0 (Seamless Interaction)",
                                                  "streams": rows}, indent=1))
    print(f"wrote {len(rows)} streams", flush=True)


if __name__ == "__main__":
    main()
