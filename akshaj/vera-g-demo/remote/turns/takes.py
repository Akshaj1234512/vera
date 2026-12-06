"""Word timeline per PersonaPlex take (12.5 Hz text tokens): when the robot starts/stops vs the question end."""
import json, sys
qs = json.load(open("questions.json"))
def words(path):
    toks = json.load(open(path)); out = []
    for k, t in enumerate(toks):
        if t not in ("PAD", "EPAD") and t.strip():
            out.append((k / 12.5, t))
    return out
def answer(path, q_len):
    w = words(path)
    early = [x for x in w if x[0] < q_len - 0.3]
    after = [x for x in w if x[0] >= q_len - 0.3]
    end = None
    if after:                      # answer ends at the first >=2.5 s pause after the robot starts
        end = after[0][0]
        for (t0, _), (t1, _) in zip(after, after[1:]):
            if t1 - t0 > 2.5: break
            end = t1
    text = "".join(t for t0, t in after if end is not None and t0 <= end)
    return dict(early="".join(t for _, t in early), start=after[0][0] if after else None, end=end, text=text)
if __name__ == "__main__":
    for i, q in enumerate(qs):
        print(f"\nQ{i} ({q['q_len']:.1f}s): {q['text'][-90:]}")
        for s in (1, 2):
            try: a = answer(f"a{i}_s{s}.json", q["q_len"])
            except FileNotFoundError: print("  seed", s, "pending"); continue
            print(f"  seed {s}: during-question={a['early']!r}  start={a['start']} end={a['end']}\n     {a['text'][:400]}")
