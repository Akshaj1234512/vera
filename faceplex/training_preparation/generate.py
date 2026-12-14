"""Produce bounded Phase 10A speaking and SemReact batches from local checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..speech_features.extract import DATA


ROOT = DATA/"phase10a"
TOPICS = (
    "a puzzle club that received the wrong boxes", "a picnic moved because of wind",
    "a borrowed cookbook with an annotation", "a library event with a room mix-up",
    "building a bookshelf with an unlabeled screw", "a surprise at the flower market",
    "choosing between two repair quotes", "a lost bus ticket", "a sibling's baking disaster",
    "a confusing schedule for a street fair", "a bird seen from a garden bench",
    "the wrong recording at a school concert", "a kayaking trip with a changed meeting point",
    "dividing up leftover craft supplies", "a bookstore's missing delivery",
    "a neighbor's balcony garden", "a pottery class with too few wheels",
    "packing snacks for a long walk", "a game at a reunion that went sideways",
    "swapping shifts at an animal shelter", "a misunderstood museum map",
    "ruling out an expensive repair", "where to place a shared charging station",
    "a volunteer trying a new bread recipe", "a photo album with an unfamiliar building",
    "naming a community sports team", "what to wear for an outdoor rehearsal",
    "whether to fix a jammed window", "sorting photographs from a rainy trip",
    "collecting used instruments for a school",
)
TONE = ("warm and amused", "patient and direct", "thoughtful and uncertain", "excited and hurried",
        "quiet and supportive", "matter-of-fact", "surprised", "slightly frustrated",
        "playful", "calm and curious")


def split_for(i):
    return "validation" if i % 10 == 6 else "test" if i % 10 == 3 else "train"


def speaking(out, count, steps, device):
    import sentencepiece
    from moshi.utils.compile import no_compile
    from ..speech_features.extract import DEFAULT_MODEL, DEFAULT_MIMI, Extractor, digest, timelines, save_cache
    from ..synthetic.selfplay import SCENARIOS, TOKENIZER, VOICES, generate

    extraction = Extractor(DEFAULT_MODEL, DEFAULT_MIMI, device)
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(TOKENIZER))
    voice_hash = digest(VOICES)
    for i in range(count):
        name = f"speaking-{i+1:03d}"
        folder = out/name
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder/"selfplay.json"
        if marker.exists():
            continue
        topic, tone = TOPICS[i % len(TOPICS)], TONE[(i//len(TOPICS)+3*i) % len(TONE)]
        voices = SCENARIOS[i % len(SCENARIOS)][1]
        prompt = (
            f"You are Alex talking with Jamie about {topic}. Sound {tone}. Open with a short, specific question "
            "and wait for Jamie. Take brief natural turns, vary your sentence length, pause, and listen.",
            f"You are Jamie talking with Alex about {topic}. Let Alex start. Sound {TONE[(i+4)%len(TONE)]}. "
            "Answer briefly, occasionally ask a question or give a short backchannel. Allow pauses.",
        )
        arrays, _, report = generate(extraction, tokenizer, VOICES, (topic, voices, *prompt), steps, 30001+i)
        raw = folder/"audio.npz"
        np.savez_compressed(raw, **arrays)
        identity = dict(extraction.identity, source=dict(id=name, frames=steps*2, sha256=digest(raw),
                        split=split_for(i), records=[f"{name}/A", f"{name}/B"]), voices_sha256=voice_hash)
        with no_compile():
            f, fr = extraction.extract(arrays["audio"])
        save_cache(folder/"features.safetensors", identity, f | timelines(steps*2), fr)
        report.update(audio_sha256=identity["source"]["sha256"], split=split_for(i), phase4=fr)
        marker.write_text(json.dumps(report, indent=2)+"\n")
        print(name, report["generation_s"], report["active_frames"], flush=True)


SHAKE_SCENES = (
    ("validation", "an engineer spots that a budget spreadsheet mixed cents and dollars", "agent", "calm objection"),
    ("validation", "a friend proposes eating food left outside overnight", "user", "gentle caution"),
    ("test", "a designer finds an original proof that contradicts a city planning rumor", "agent", "factual correction"),
    ("test", "a hiker proposes crossing a stream at the widest point after rain", "agent", "practical disagreement"),
)


def semreact(out, count, url, workers, shake_coverage=False):
    from ..semreact.dialogues import QWEN, QWEN_REVISION, complete, generation_prompt, parse, verify_sentences
    from ..semreact.dialogues import verification_prompt

    def run(i):
        folder = out/f"semreact-{i+1:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder/"dialogue.json"
        if dest.exists():
            return
        seed = 18001+17*i
        topic = (TOPICS[i % len(TOPICS)], TONE[(i+3*i//len(TOPICS)) % len(TONE)], "conversational",
                 ("friends", "neighbors", "colleagues", "siblings")[i%4],
                 ("supportive", "skeptical", "reflective", "surprised")[i%4])
        turns = (3, 5, 3, 5, 7)[i%5]
        budget = [1, 1, 1, 1, int(i%3 != 1)]
        extra = ("Use 35 to 70 words total. Give the scene a specific fact, two coherent viewpoints, "
                 "and several ordinary neutral sentences. Convey agreement, disagreement or uncertainty "
                 "through context without repeatedly using explicit cue words. Vary questions and statement syntax.")
        split, required = split_for(i), None
        if shake_coverage:
            split, scene, required, stance = SHAKE_SCENES[i-108]
            topic = (scene, "natural", "conversational", "peers", stance)
            turns, budget = 5, [1, 1, 0, 1, 0]
            role = "the agent during their own line" if required=="agent" else "the agent while listening to the user's line"
            extra += f" Include a context-specific refusal or correction that warrants a shake by {role}. Label it shake."
        begin = perf_counter()
        rejected = []
        for attempt in range(3):
            raw, usage = complete(url, generation_prompt(topic, turns, budget)+"\n"+extra, seed+attempt, turns=turns)
            try:
                script = parse(raw)
            except (ValueError, KeyError, TypeError) as error:
                rejected.append(str(error))
                continue
            verify_sentences(script, lambda prompt: complete(url, prompt, seed, verify=True)[0])
            if required and not any(s["speaker"]==required and s["verified"]=="shake" for s in script):
                rejected.append("No blindly verified shake in the requested state")
                continue
            for j, s in enumerate(script):
                # Independently assess proposed neutral utterances too. Audit disagreement
                # without creating a non-idle target that the generator did not propose.
                if s["proposed"] == "idle":
                    s["verifier_reply"] = complete(url, verification_prompt(script[j-1] if j else None, s),
                                                   seed, verify=True)[0]
            data = dict(id=folder.name, split=split, sentences=script, seed=seed,
                        topic=topic, model=QWEN, revision=QWEN_REVISION, quantization="Q4_K_M",
                        elapsed_s=perf_counter()-begin, generation_seed=seed+attempt, budget=budget,
                        rejected_attempts=rejected, completion_usage=usage)
            dest.write_text(json.dumps(data, indent=2)+"\n")
            print(folder.name, data["split"], round(data["elapsed_s"], 1),
                  [(s["speaker"], s["verified"]) for s in script if s["verified"] != "idle"], flush=True)
            return
        (folder/"rejected.json").write_text(json.dumps(rejected, indent=2)+"\n")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(108,108+len(SHAKE_SCENES)) if shake_coverage else range(count)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("speaking", "semreact"))
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--url", default="http://127.0.0.1:18076")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--shake-coverage", action="store_true")
    cfg = p.parse_args()
    target = cfg.out/cfg.kind
    if cfg.kind == "speaking":
        speaking(target, cfg.count, cfg.steps, cfg.device)
    else:
        semreact(target, cfg.count, cfg.url, cfg.workers, cfg.shake_coverage)
