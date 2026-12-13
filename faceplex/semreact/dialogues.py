"""Generate SemReact scripts and verify proposed avatar reactions blind."""

import argparse
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np


ROOT = Path("data/faceplex/phase7")
TAGS = ("idle", "nod", "shake", "tilt")
QWEN = "Qwen/Qwen2.5-14B-Instruct-GGUF"
QWEN_REVISION = "b466e1f8c07172155743e8e1307507d8a4f91fbd"
TOPICS = [
    ("taking recycling to the wrong collection point", "matter-of-fact", "casual", "neighbors", "skeptical"),
    ("deciding when to leave for a hiking trail", "friendly", "informal", "friends", "supportive"),
    ("finding an unexpectedly heavy parcel", "surprised", "casual", "siblings", "astonished"),
    ("planning a book-club meeting after a cancellation", "warm", "informal", "classmates", "empathetic"),
    ("replacing a borrowed kitchen tool", "thoughtful", "plainspoken", "housemates", "being asked for an opinion"),
    ("choosing between two bicycle repair quotes with unclear parts and labor",
     "hesitant", "casual", "friends", "being asked for an opinion"),
]
REPLY = re.compile(r"\b(nod|shake|tilt|none)\b", re.IGNORECASE)
DANGLING = re.compile(r"\b(?:and|or|but|the|a|to|with|at|of)\s*[.!?]?$", re.IGNORECASE)
SENTENCE_SCHEMA = {
    "type": "object", "required": ["text", "tag", "intensity"], "additionalProperties": False,
    "properties": {"text": {"type": "string"}, "tag": {"enum": list(TAGS)},
                   "intensity": {"enum": [1, 2, 3]}},
}
TURN_SCHEMA = {
    "type": "object", "required": ["speaker", "sentences"], "additionalProperties": False,
    "properties": {"speaker": {"enum": ["user", "agent"]},
                   "sentences": {"type": "array", "items": SENTENCE_SCHEMA, "minItems": 1, "maxItems": 6}},
}


def parse(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    obj = json.loads(text)
    turns = obj["turns"]
    if not isinstance(turns, list) or not 3 <= len(turns) <= 9:
        raise ValueError("Expected three to nine alternating turns")
    sentences = []
    for i, turn in enumerate(turns):
        role = ("user", "agent")[i % 2]
        if turn["speaker"].strip().lower() != role or not 1 <= len(turn["sentences"]) <= 6:
            raise ValueError("Invalid speaker order or sentence count")
        for sentence in turn["sentences"]:
            msg = sentence["text"].strip()
            tag = sentence["tag"].strip().lower()
            tag = "idle" if tag == "none" else tag
            if not 3 <= len(msg) <= 400 or tag not in TAGS or DANGLING.search(msg):
                raise ValueError("Invalid sentence text or reaction tag")
            intensity = int(np.clip(int(sentence["intensity"]), 1, 3))
            sentences.append(dict(turn=i, speaker=role, text=msg, proposed=tag, intensity=intensity))
    user = [s for s in sentences if s["speaker"] == "user"]
    if len(user) < 2 or all(s["proposed"] == "idle" for s in user):
        raise ValueError("The script needs at least two user sentences and a non-idle listener proposal")
    return sentences


def generation_prompt(topic, turns, budget):
    situation, tone, register, relation, stance = topic
    tilt = ("Give the agent an explicitly hesitant sentence about whether a plan will work and label that "
            "sentence tilt. " if budget[4] else "")
    return f"""Write a natural short spoken-English conversation about {situation}.
The participants are {relation}. Tone: {tone}. Register: {register}. The agent's stance is {stance}.
Use {turns} alternating turns, user first. A turn can contain several SHORT sentences, generally 4–10 words each.
Every sentence must be complete, with natural terminal punctuation and no dangling words.
Write 60–95 words total. Every response must contain a turns array with {turns} objects.
Each object has speaker and sentences. Each element of sentences is an object with text, tag and intensity.
For every sentence, label the AGENT'S physical reaction. In a user sentence this is the agent as listener.
In an agent sentence it is the agent's own speaking gesture.
Use nod for agreement or acknowledgement, shake for negation or disagreement, tilt for uncertainty,
confusion or deliberation, and idle for ordinary neutral sentences. Do not describe gestures inside the speech.
Create distinct natural contexts for these approximate budgets: user/listening {budget[0]} nods,
{budget[1]} shakes and {budget[2]} tilts. Agent/speaking {budget[3]} nods or shakes total and {budget[4]} tilts.
At least one USER sentence must have a non-idle tag. For example, a clear shared conclusion can get a
listener nod; an implausible suggestion can invite a listener shake. Make uncertainty apparent when
using tilt. {tilt}Choose intensity 1–3, using 3 at most once. Preserve natural turn-taking."""


def verification_prompt(previous, current):
    target = ("Predict the avatar's silent listener reaction to this user sentence."
              if current["speaker"] == "user" else "Predict the gesture the avatar makes during its own current sentence.")
    prior = f"{previous['speaker']}: {previous['text']}" if previous else "(start of conversation)"
    return f"""{target}
Previous sentence: {prior}
Current {current['speaker']} sentence: {current['text']}
Reply with exactly one word: nod, shake, tilt, or none.
Nod means clear agreement or acknowledgement. Shake means rejection, explicit negation or disbelief.
Tilt means clear uncertainty, confusion or thinking through a question. Choose none if the moment is neutral or ambiguous."""


def complete(url, prompt, seed, verify=False, turns=None):
    body = dict(messages=[dict(role="user", content=prompt)], seed=seed,
                temperature=0.0 if verify else .95, top_p=1.0 if verify else .95,
                max_tokens=4 if verify else 1800)
    if not verify:
        schema = {"type": "object", "required": ["turns"], "additionalProperties": False,
                  "properties": {"turns": {"type": "array", "items": TURN_SCHEMA,
                                           "minItems": turns, "maxItems": turns}}}
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "semreact_dialogue", "schema": schema}}
    req = Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=240) as reply:
        result = json.load(reply)
    return result["choices"][0]["message"]["content"], result.get("usage", {})


def verify_sentences(sentences, predict):
    for i, s in enumerate(sentences):
        label = s["proposed"]
        s.update(verified="idle", verifier_reply=None)
        if label != "idle":
            reply = predict(verification_prompt(sentences[i-1] if i else None, s))
            result = REPLY.search(reply)
            s["verifier_reply"] = reply
            if result and result.group(1).lower() == label:
                s["verified"] = label
    return sentences


def generate(url, out, start, count):
    for i in range(start, start + count):
        name = f"semreact-{i+1:03d}"
        folder = out/name
        folder.mkdir(parents=True, exist_ok=True)
        if (folder/"dialogue.json").exists():
            raise FileExistsError(f"{name} already exists")
        seed = 1707+i
        rng = np.random.default_rng(seed)
        turns = int(rng.choice([3, 5, 7], p=[.30, .45, .25]))
        budget = [int(rng.integers(a, b)) for a, b in [(2, 4), (1, 3), (1, 3), (1, 3), (0, 2)]]
        coverage = i == 5
        if coverage:
            budget[4] = 1
        prompt = generation_prompt(TOPICS[i], turns, budget)
        t0, attempts = perf_counter(), []
        for attempt in range(4):
            raw, usage = complete(url, prompt, seed+attempt, turns=turns)
            try:
                script = parse(raw)
                verify_sentences(script, lambda prompt: complete(url, prompt, seed, verify=True)[0])
                if not any(s["verified"] != "idle" and s["speaker"] == "user" for s in script):
                    raise ValueError("No listener reaction survived the blind pass")
                if coverage and not any(s["verified"] == "tilt" and s["speaker"] == "agent" for s in script):
                    raise ValueError("No speaking tilt survived the blind pass in the coverage dialogue")
            except (ValueError, KeyError, TypeError) as exc:
                attempts.append(str(exc))
                (folder/f"rejected-{attempt}.txt").write_text(raw)
                continue
            break
        else:
            raise ValueError(f"{name}: no verified script after four attempts: {attempts}")
        data = dict(id=name, topic=TOPICS[i], seed=seed, generation_seed=seed+attempt, requested_turns=turns,
                    budget=budget, model=QWEN, revision=QWEN_REVISION, quantization="Q4_K_M",
                    elapsed_s=perf_counter()-t0, completion_usage=usage, rejected_attempts=attempts,
                    split=("validation" if i == 3 else "test" if i == 4 else "train"), sentences=script)
        (folder/"dialogue.json").write_text(json.dumps(data, indent=2)+"\n")
        print(name, len(script), [(s["speaker"], s["verified"]) for s in script if s["verified"] != "idle"],
              round(data["elapsed_s"], 2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18073")
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    if not (0 <= args.start < len(TOPICS) and 1 <= args.count <= len(TOPICS) - args.start):
        parser.error("Choose available pilot topics")
    generate(args.url, args.out, args.start, args.count)


if __name__ == "__main__":
    main()
