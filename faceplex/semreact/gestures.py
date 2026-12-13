"""Sentence-aligned head offsets following FacePlex v2 Appendix A.4."""

import numpy as np


FPS = 25
TAGS = ("idle", "nod", "shake", "tilt")
LOW = np.array([-.35, -.60, -.40])
HIGH = np.array([.50, .60, .40])


def cosine(x):
    return .5 - .5 * np.cos(np.pi * np.clip(x, 0., 1.))


def persona(rng):
    return dict(expressivity=float(rng.uniform(.8, 1.2)), tempo=float(rng.uniform(.9, 1.1)),
                blink_rate=float(rng.uniform(.8, 1.2)), latency=float(rng.uniform(.18, .38)))


def parameters(tag, intensity, rng, style):
    a, express = intensity, style["expressivity"]
    if tag == "nod":
        cycles = int(rng.integers(2, 4))
        f = float(rng.uniform(1.7, 2.5)*style["tempo"])
        return dict(tag=tag, axis=0, amplitude=(.11 + .025*a)*express, cycles=cycles, frequency=f,
                    duration=cycles/f, blink_requested=bool(rng.random() < min(1., .5*style["blink_rate"])))
    if tag == "shake":
        cycles = int(rng.integers(2, 5))
        f = float(rng.uniform(1.6, 2.8))
        return dict(tag=tag, axis=1, amplitude=(.13 + .05*a)*express, cycles=cycles, frequency=f,
                    duration=cycles/f, decay=.4)
    if tag == "tilt":
        rise, hold, fall = [float(v) for v in (rng.uniform(.5, .9), rng.uniform(.25, .55), rng.uniform(.6, 1.))]
        return dict(tag=tag, axis=2, amplitude=(.08 + .05*a)*express, duration=rise+hold+fall,
                    rise=rise, hold=hold, fall=fall)
    if tag != "idle":
        raise ValueError(f"Unknown reaction {tag}")
    return dict(tag=tag, axis=0, amplitude=0., duration=0.)


def curve(t, p):
    x = np.clip(np.asarray(t), 0., p["duration"])
    tag = p["tag"]
    if tag == "nod":
        values = (1 - np.cos(2*np.pi*p["frequency"]*x))/2
    elif tag == "shake":
        phase = p["frequency"]*x
        edge = cosine(phase/.25) * cosine((p["cycles"]-phase)/.25)
        values = np.sin(2*np.pi*phase)*np.exp(-p["decay"]*phase)*edge
    elif tag == "tilt":
        values = cosine(x/p["rise"]) * cosine((p["duration"]-x)/p["fall"])
    else:
        return np.zeros_like(x)
    return np.where((t > 0) & (t < p["duration"]), values*p["amplitude"], 0.)


def schedule(sentences, rng, style):
    out, previous = [], -10.
    for i, sentence in enumerate(sentences):
        tag = sentence["verified"]
        if tag == "idle":
            continue
        a, b = sentence["start_24k"]/24000, sentence["end_24k"]/24000
        speaking = sentence["speaker"] == "agent"
        anchor = a + .25*(b-a) if speaking else b + max(.06, style["latency"] + .1*rng.normal())
        onset = max(anchor, previous + 1.2)
        p = parameters(tag, sentence["intensity"], rng, style)
        out.append(dict(sentence=i, expected_own_speech=speaking, intensity=sentence["intensity"],
                        anchor_s=float(anchor), onset_s=float(onset), end_s=float(onset+p["duration"]), **p))
        previous = onset
    return out


def speech_flags(sentences, frames):
    own = np.zeros((2, frames), dtype=bool)
    for s in sentences:
        role = 0 if s["speaker"] == "agent" else 1
        a, b = s["start_24k"], s["end_24k"]
        start, end = max(0, a//960-1), min(frames, (b+959)//960+2)
        own[role, start:end] = True
    return own


def soften(own):
    weights = np.diff(cosine(np.linspace(0, 1, 7)))
    return np.convolve(np.pad(own.astype(float), (2, 3), mode="edge"), weights, mode="valid")


def compose(base, own, sentences, events):
    frames = len(base)
    t = np.arange(frames) / FPS
    delta = np.zeros((frames, 3), dtype=np.float32)
    labels = np.zeros(frames, dtype=np.uint8)
    valid = np.ones(frames, dtype=bool)
    phase = np.zeros(frames, dtype=np.float32)
    for event in events:
        active = (t >= event["onset_s"]) & (t < event["end_s"])
        signal = curve(t-event["onset_s"], event)
        if event["end_s"] > frames/FPS:
            signal *= cosine(np.maximum(0, t[-1]-t)/.24)
        delta[:, event["axis"]] += signal.astype(np.float32)
        # If two gestures overlap, the newer onset supplies the categorical label.
        labels[active] = TAGS.index(event["tag"])
        phase[active] = (t[active]-event["onset_s"])/event["duration"]
        sentence = sentences[event["sentence"]]
        same_state = own == event["expected_own_speech"]
        if event["expected_own_speech"]:
            relevant = (t >= sentence["start_24k"]/24000) & (t < sentence["end_24k"]/24000)
        else:
            relevant = t < sentence["end_24k"]/24000 + 1.2 + event["duration"]
            if event["onset_s"] >= sentence["end_24k"]/24000 + 1.2:
                relevant[:] = False
        valid[active] = same_state[active] & relevant[active]
        event["active_frames"] = int(active.sum())
        event["matching_frames"] = int((active & same_state & relevant).sum())

    pose = np.asarray(base, dtype=np.float32).copy()
    faded = base[:, 100:103] * (.60 + .40*soften(own)[:, None])
    pose[:, 100:103] = np.clip(faded + delta, LOW, HIGH)
    pose[:, 103] = np.clip(pose[:, 103], 0., .40)
    clipped = (faded + delta < LOW) | (faded + delta > HIGH)
    delta_valid = np.broadcast_to((valid & (labels > 0))[:, None], delta.shape).copy() & ~clipped
    return dict(motion=pose, gesture_delta=delta, gesture_delta_valid=delta_valid,
                reaction=labels, reaction_valid=valid, phase=phase, clipped_head=clipped)
