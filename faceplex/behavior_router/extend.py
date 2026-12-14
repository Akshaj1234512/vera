"""Generate a bounded SemReact extension with independent verification."""

import argparse
import json
from pathlib import Path

from ..semreact.dialogues import QWEN, QWEN_REVISION, complete, generation_prompt, parse, verify_sentences
from ..speech_features.extract import DATA


# Assign complete dialogues before generation. Both motion realizations inherit the split.
TOPICS = (
    ("train", ("choosing a cooking substitute when the package has unclear instructions", "curious",
               "casual", "friends", "engaged but sometimes lost"), (("agent", "tilt"),)),
    ("train", ("identifying which delivery belongs to a neighbor despite smudged labels", "thoughtful",
               "plainspoken", "neighbors", "being asked for an opinion"), (("agent", "tilt"),)),
    ("validation", ("deciding which used bicycle fits when the listing omits its frame size", "hesitant",
                    "casual", "siblings", "being asked for an opinion"), (("agent", "tilt"),)),
    ("test", ("picking a train ticket after seeing conflicting transfer times and prices", "thoughtful",
              "casual", "classmates", "skeptical"), (("agent", "tilt"), ("user", "shake"))),
)


def generate(out, url):
    out.mkdir(parents=True, exist_ok=True)
    for i, (split, topic, required) in enumerate(TOPICS):
        name = f"coverage-{i+1:03d}"
        folder = out/name
        folder.mkdir(exist_ok=True)
        dest = folder/"dialogue.json"
        if dest.exists():
            raise FileExistsError(dest)
        budget = [1, 1, 1, 1, 2]
        turns, seed = 5, 39801+i*39
        prompt = generation_prompt(topic, turns, budget) + """
For each tagged speaking tilt, have the agent use unmistakable spoken uncertainty, deliberation or
confusion in a full sentence about the actual choice, for example an authentic 'I wonder whether...'
or 'How would we tell which one fits?' Avoid explicit rejection in those speaking sentences.
Include a separate user statement that the agent clearly disagrees with or finds implausible.
Keep the discussion coherent and retain one or more naturally neutral utterances."""
        rejected = []
        for attempt in range(4):
            raw, usage = complete(url, prompt, seed+attempt, turns=turns)
            try:
                script = parse(raw)
                verify_sentences(script, lambda p: complete(url, p, seed, verify=True)[0])
                tags = {(s["speaker"], s["verified"]) for s in script if s["verified"] != "idle"}
                if not tags.issuperset(required) or not any(r == "user" for r, _ in tags):
                    raise ValueError(f"Blind verification did not establish the target coverage ({sorted(tags)})")
            except (ValueError, KeyError, TypeError) as fail:
                rejected.append(str(fail))
                (folder/f"rejected-{attempt}.txt").write_text(raw)
                print(name, attempt+1, rejected[-1], flush=True)
                continue
            data = dict(id=name, split=split, topic=topic, budget=budget, seed=seed,
                        generation_seed=seed+attempt, requested_turns=turns, model=QWEN,
                        revision=QWEN_REVISION, quantization="Q4_K_M", rejected_attempts=rejected,
                        completion_usage=usage, sentences=script)
            dest.write_text(json.dumps(data, indent=2)+"\n")
            print(name, split, sorted(tags), flush=True)
            break
        else:
            print(f"{name}: no accepted dialogue within four attempts", flush=True)


def recover_test(out, url):
    """Reverify a candidate that expands the held-out set's non-idle coverage."""
    name = "coverage-004"
    folder = out/name
    dest = folder/"dialogue.json"
    if dest.exists():
        raise FileExistsError(dest)
    seed, (_, topic, _) = 39801+3*39, TOPICS[-1]
    candidates = []
    for raw_path in sorted(folder.glob("rejected-*.txt")):
        try:
            script = parse(raw_path.read_text())
        except (ValueError, KeyError, TypeError):
            continue
        verify_sentences(script, lambda p: complete(url, p, seed, verify=True)[0])
        tags = {(s["speaker"], s["verified"]) for s in script if s["verified"] != "idle"}
        kinds = {tag for _, tag in tags}
        print(raw_path.name, "blind recheck", sorted(tags), flush=True)
        if kinds.intersection({"shake", "tilt"}) and any(role == "user" for role, _ in tags):
            index = int(raw_path.stem.rsplit("-", 1)[1])
            candidates.append((len(kinds), len(tags), -index, script, tags))
    if not candidates:
        print(f"{name}: no script met the alternate test coverage rule", flush=True)
        return
    _, _, neg_index, script, tags = max(candidates, key=lambda x: x[:3])
    meta = dict(id=name, split="test", topic=topic, seed=seed, generation_seed=seed-neg_index,
                model=QWEN, revision=QWEN_REVISION, quantization="Q4_K_M", sentences=script,
                coverage_policy="ranked rejected scripts by number of distinct blindly reverified reactions")
    dest.write_text(json.dumps(meta, indent=2)+"\n")
    print(name, "test", sorted(tags), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA/"phase9/coverage")
    parser.add_argument("--url", default="http://127.0.0.1:18074")
    parser.add_argument("--recover-test", action="store_true")
    args = parser.parse_args()
    (recover_test if args.recover_test else generate)(args.out, args.url)
