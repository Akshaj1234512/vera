"""Cut Seamless streams into 500 ms chunks: speech/motion features at the boundary, the listener's next move as the label.

Question: at a 500 ms boundary, can we tell whether the person is about to acknowledge in the
next 500 ms (no signal / neutral nod / enthusiastic), and does PersonaPlex help beyond audio and
the person's own recent motion?

Label = Rishabh's `human_intent` rule (speech_ai/human.py) applied to the person's *measured*
next 500 ms of Seamless motion: a head drop >= 3 deg is an acknowledgment, which is enthusiastic
with a smile, a brow raise or a nod >= 8 deg. It is a rule on real motion, not a human rating.
Chunk selection follows gr_dataset.build (same validity checks, same 500 ms grid), but keeps every
chunk instead of subsampling no-signal ones.

Input streams must come from `gr-prepare --embeddings` (context = 8 audio + 4096 PersonaPlex + 1).
Rishabh's code is imported unchanged from $RISHABH_CODE: the root of a checkout of the
`rishabh-gr-model` branch (the folder that contains speech_ai/).

  RISHABH_CODE=... python richard/cue/build_chunks.py STREAMS_JSON OUT.npz
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

if not os.environ.get("RISHABH_CODE"):
    sys.exit("Set RISHABH_CODE to the root of a rishabh-gr-model checkout (the folder that contains speech_ai/).")
sys.path.insert(0, os.environ["RISHABH_CODE"])
from speech_ai.gr_data import load_stream  # noqa: E402
from speech_ai.gr_dataset import participant_groups  # noqa: E402
from speech_ai.human import HUMAN_CHANNELS, LABELS, human_intent  # noqa: E402

STEPS = 10      # 500 ms at 20 Hz
AUDIO = 8
STATES = 4096
PP_FRAMES = 7   # PersonaPlex runs at 12.5 Hz, so the last 500 ms holds about 6-7 distinct states


def chunks(streams_json: Path):
    index = json.loads(streams_json.read_text())
    groups = participant_groups(index["streams"])
    out = {k: [] for k in ("audio", "motion", "pp_last", "pp_mean", "pp_available", "label", "group", "stream", "time_s")}
    for meta in index["streams"]:
        times, human, context = load_stream(streams_json.parent / meta["stream"])
        if context.shape[1] != AUDIO + STATES + 1:
            raise ValueError(f"{meta['stream']}: expected {AUDIO + STATES + 1} context dims, got {context.shape[1]}")
        for k in range(STEPS, len(times) - STEPS, STEPS):
            history, future = human[k - STEPS:k], human[k:k + STEPS]
            if future[:, -1].mean() < 0.9 or history[:, -1].mean() < 0.5 or not human[k - 2:k, -1].all():
                continue
            window = context[k - STEPS:k]
            out["audio"].append(window[:, :AUDIO].ravel())
            out["motion"].append(history.ravel())                      # 21 channels + validity, 10 frames
            out["pp_last"].append(window[-1, AUDIO:AUDIO + STATES].astype(np.float16))
            out["pp_mean"].append(window[-PP_FRAMES:, AUDIO:AUDIO + STATES].mean(0).astype(np.float16))
            out["pp_available"].append(window[-1, -1])
            out["label"].append(LABELS.index(human_intent(future[:, :-1])))
            out["group"].append(groups[meta["stream"]])
            out["stream"].append(meta["agent"])
            out["time_s"].append(times[k - 1])
    return {k: np.asarray(v) for k, v in out.items()}, index["split"]


def main():
    streams_json, out = Path(sys.argv[1]), Path(sys.argv[2])
    data, split = chunks(streams_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, labels=np.array(LABELS), human_channels=np.array(HUMAN_CHANNELS), split=split, **data)
    counts = {LABELS[i]: int((data["label"] == i).sum()) for i in range(len(LABELS))}
    print(json.dumps({"split": split, "chunks": len(data["label"]), "streams": len(set(data["stream"])),
                      "groups": len(set(data["group"])), "by_label": counts,
                      "pp_available": float(data["pp_available"].mean())}))


if __name__ == "__main__":
    main()
