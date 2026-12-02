"""Experiments on A2F-3D v3.0 (+ A2E when available) driving Samhita's rig. Results -> results/*.json.

    python experiments.py stimuli      # build the test audio set (data/stimuli, regenerable)
    python experiments.py corpus       # cache A2F runs over the corpus (also the landmark calibration set)
    python experiments.py <name>       # one experiment; `python experiments.py all` runs them in order
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import pipeline as P
import retarget as RT
from a2f import ARKIT, load_audio
from rig import CHANNELS, HIGH, LOW, Rig, lip_aperture

HERE = Path(__file__).resolve().parent
RISHABH = HERE.parent
SAMPLES = HERE / "cache" / "Audio2Face-3D-Samples" / "example_audio"
STIM = HERE / "data" / "stimuli"
RESULTS = HERE / "results"
SEAMLESS_TEST = RISHABH / "data" / "seamless-motion" / "naturalistic-test"
DYAPLEX_AGENT = RISHABH / "runs" / "dyaplex-e2e" / "agent.wav"
SR = 16000
TEXT = ("Thanks for waiting. I looked at the results this morning, and honestly, they are better than I expected. "
        "The robot kept eye contact, it nodded at the right moments, and nobody noticed the delay.")


def save(name: str, data: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(f"wrote {path.relative_to(HERE)}")
    return path


def write_wav(path: Path, x: np.ndarray) -> Path:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(x, -1, 1).astype(np.float32), SR, subtype="PCM_16")
    return path


def tts(path: Path, text: str, voice: str, rate: int) -> np.ndarray:
    path.parent.mkdir(parents=True, exist_ok=True)
    aiff = path.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(aiff), text], check=True)
    x = load_audio(aiff)
    aiff.unlink()
    return x


def stimuli() -> dict:
    """Controlled test audio: speakers, rates, styles, silence, noise, SNRs, overlapping speech."""
    rng = np.random.default_rng(0)
    out = {}
    voices = {"tts_daniel_gb": ("Daniel", 175), "tts_flo_us": ("Flo (English (US))", 175),
              "tts_fred_us": ("Fred", 175), "tts_eddy_fast": ("Eddy (English (US))", 320),
              "tts_eddy_slow": ("Eddy (English (US))", 110), "tts_whisper": ("Whisper", 160)}
    speech = {}
    for name, (voice, rate) in voices.items():
        try:
            speech[name] = tts(STIM / f"{name}.wav", TEXT, voice, rate)
            out[name] = str(write_wav(STIM / f"{name}.wav", speech[name]))
        except subprocess.CalledProcessError:
            print(f"skip {name}: voice {voice!r} unavailable")
    base = speech["tts_daniel_gb"]
    rms = np.sqrt(np.mean(base ** 2))
    out["silence"] = str(write_wav(STIM / "silence.wav", np.zeros(5 * SR)))
    out["white_noise"] = str(write_wav(STIM / "white_noise.wav", rng.standard_normal(5 * SR) * rms))
    pink = np.cumsum(rng.standard_normal(5 * SR)); pink -= np.convolve(pink, np.ones(400) / 400, "same")
    out["pink_noise"] = str(write_wav(STIM / "pink_noise.wav", pink / pink.std() * rms))
    for snr in (10, 0):
        noise = rng.standard_normal(len(base)) * rms / 10 ** (snr / 20)
        out[f"speech_snr{snr}"] = str(write_wav(STIM / f"speech_snr{snr}.wav", base + noise))
    # Partner speech leaking into the robot's audio at -12 dB, then real overlap (two talkers at once).
    other = speech["tts_flo_us"]
    pad = np.zeros(SR)
    a = np.concatenate([base, pad, np.zeros(len(other))])
    b = np.concatenate([np.zeros(len(base) + len(pad)), other])
    out["turns_with_bleed"] = str(write_wav(STIM / "turns_with_bleed.wav", a + 0.25 * b))
    start = len(base) // 2  # the partner starts talking halfway through and keeps going
    over = np.zeros(start + len(other)); over[:len(base)] += base; over[start:] += other
    out["overlap_two_talkers"] = str(write_wav(STIM / "overlap_two_talkers.wav", over))
    # Speech, a 2 s pause (listening), then speech again: does the face settle when the robot is silent?
    out["speech_pause_speech"] = str(write_wav(STIM / "speech_pause_speech.wav",
                                               np.concatenate([base[:4 * SR], np.zeros(2 * SR), base[4 * SR:8 * SR]])))
    return out


def corpus_items() -> list[tuple[str, Path, str, str | None]]:
    """(name, audio, identity, emotion) for the calibration / evaluation corpus."""
    clips = ["Claire_anger", "Claire_joy_mandarin", "Claire_neutral", "Claire_outofbreath_mandarin",
             "Claire_sadness_16khz_20_sec", "Mark_anger", "Mark_joy", "Mark_neutral", "Mark_outofbreath", "Mark_sadness"]
    items = []
    for clip in clips:
        emo = clip.split("_")[1]
        tag = {"anger": "anger:1", "joy": "joy:1", "sadness": "sadness:1", "outofbreath": "outofbreath:1"}.get(emo)
        for identity in ("Claire", "James", "Mark"):
            items.append((f"{clip}|{identity}|neutral", SAMPLES / f"{clip}.wav", identity, None))
            if tag:
                items.append((f"{clip}|{identity}|{tag}", SAMPLES / f"{clip}.wav", identity, tag))
    for wav in sorted(STIM.glob("tts_*.wav")):
        items.append((f"{wav.stem}|Claire|neutral", wav, "Claire", None))
    return items


def corpus() -> dict:
    rows, t0 = [], time.time()
    for name, wav, identity, emo in corpus_items():
        r = P.analyze(wav, identity, emo)
        rows.append({"name": name, **r["meta"]["timing"]})
        print(f"{name:55s} rtf {r['meta']['timing']['realtime_factor']:.3f}")
    (HERE / "cache" / "calibration_features.npy").unlink(missing_ok=True)
    return save("corpus", {"runs": rows, "wall_s": time.time() - t0})


def envelope(samples: np.ndarray, fps: float, n: int) -> np.ndarray:
    hop = SR / fps
    out = np.zeros(n)
    for t in range(n):
        seg = samples[int(t * hop):int((t + 1) * hop)]
        out[t] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0.0
    return out


def _r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else float("nan")


def best_lag(x, y, fps, max_s=0.3):
    """Lag (s) maximizing corr(x[t], y[t + lag]); + means y trails x."""
    best = (-2.0, 0.0)
    for k in range(-int(max_s * fps), int(max_s * fps) + 1):
        a, b = (x[:len(x) - k], y[k:]) if k >= 0 else (x[-k:], y[:len(y) + k])
        best = max(best, (_r(a, b), k / fps))
    return best[1], best[0]


def rig_metrics(rig: Rig, result: dict, q: np.ndarray, samples: np.ndarray, video=None, audio=None,
                arrays: dict | None = None, **sim) -> dict:
    fps = float(result["fps"])
    out = rig.simulate(q, fps, video=video, audio=audio, **sim)
    meas, lm = out["measured"], out["landmarks"]
    rest = lm[0] if np.allclose(q[0], 0) else rig.simulate(np.zeros((30, 27)), fps)["landmarks"][-1]
    rf = RT.rig_features(lm, rest, rig.landmark_names)
    af = result["features"]
    env = envelope(samples, fps, len(q))
    if arrays is not None:
        arrays.update(measured=meas, rig_features=rf, envelope=env)
    span = np.maximum(np.abs(LOW), np.abs(HIGH))
    norm = meas / np.where(span > 0, span, 1)
    jerk = np.abs(np.diff(norm, 3, axis=0)).mean() * fps ** 3 if len(norm) > 3 else float("nan")
    lag, lag_r = best_lag(env, rf[:, 0], fps)
    group = lambda names: float(np.percentile(np.abs(norm[:, [CHANNELS.index(n) for n in names]]), 99))  # noqa: E731
    return {
        "transfer_r": {f: _r(af[:, i], rf[:, i]) for i, f in enumerate(RT.FEATURES)},
        "aperture_vs_audio_r": _r(env, rf[:, 0]), "aperture_vs_audio_best_lag_s": lag, "aperture_vs_audio_best_r": lag_r,
        "jaw_vs_audio_r": _r(env, meas[:, CHANNELS.index("jaw_open")]),
        "a2f_aperture_vs_audio_r": _r(env, af[:, 0]),
        "rig_aperture_mm_p99": float(np.percentile(rf[:, 0], 99) * 1e3),
        "utilization_p99": {"jaw": group(["jaw_open"]), "lips": group(["upper_lip_raise", "lower_lip_drop"]),
                            "corners": group(["mouth_left_corner", "mouth_right_corner"]),
                            "brows": group(["left_brow_raise", "right_brow_raise"]),
                            "lids": group(["left_eyelid_close", "right_eyelid_close"]),
                            "eyes": group(["left_eye_yaw", "left_eye_pitch"])},
        "command_clipped_fraction": float(np.mean((q < LOW - 1e-9) | (q > HIGH + 1e-9))),
        "rate_limited_fraction_mean": float(np.mean(list(out["report"]["rate_limited_fraction"].values()))),
        "tracking_error_norm_mean": float(np.abs((np.clip(q, LOW, HIGH) - meas) / np.where(span > 0, span, 1)).mean()),
        "jerk_norm_per_s3": float(jerk), "finite": out["report"]["finite"], "video": out["report"].get("video"),
    }


def retarget_compare() -> dict:
    """All four retarget methods on held-out corpus clips; metrics on the measured rig."""
    rig = Rig()
    clips = [("Claire_neutral", "Claire", None), ("Mark_joy", "Mark", "joy:1"), ("Mark_anger", "James", "anger:1"),
             ("Claire_sadness_16khz_20_sec", "Claire", "sadness:1")]
    rows = {}
    for clip, identity, emo in clips:
        wav = SAMPLES / f"{clip}.wav"
        result = P.analyze(wav, identity, emo)
        samples = load_audio(wav)
        for method in P.METHODS:
            t0 = time.time()
            q = P.targets(result, method, rig)
            m = rig_metrics(rig, result, q, samples)
            m["retarget_s"] = time.time() - t0
            rows[f"{clip}|{identity}|{emo}|{method}"] = m
            print(f"{clip:30s} {method:9s} aperture->rig r {m['transfer_r']['aperture']:.2f}  corners r "
                  f"{np.nanmean([m['transfer_r']['mouth_left'], m['transfer_r']['mouth_right']]):.2f}  brows r "
                  f"{np.nanmean([m['transfer_r']['brow_left'], m['transfer_r']['brow_right']]):.2f}  lids r "
                  f"{np.nanmean([m['transfer_r']['lid_left'], m['transfer_r']['lid_right']]):.2f}  rig-ap/audio r "
                  f"{m['aperture_vs_audio_r']:.2f}  clip {m['command_clipped_fraction']:.3f}")
    summary = {}
    for method in P.METHODS:
        ms = [v for k, v in rows.items() if k.endswith("|" + method)]
        summary[method] = {
            **{f"transfer_r_{f}": float(np.nanmean([m["transfer_r"][f] for m in ms])) for f in RT.FEATURES},
            **{k: float(np.nanmean([m[k] for m in ms])) for k in ("aperture_vs_audio_r", "jaw_vs_audio_r",
                                                                   "rig_aperture_mm_p99", "command_clipped_fraction",
                                                                   "rate_limited_fraction_mean", "jerk_norm_per_s3",
                                                                   "tracking_error_norm_mean")}}
    lm = P.retargeter("landmark", rig)
    return save("retarget_compare", {"summary": summary, "runs": rows,
                                     "landmark_calibration": lm.calibrate(P.corpus_features())})


def speech_envelope(audio: np.ndarray, rate: int, hz: float) -> np.ndarray:
    """Identical to dyaplex/data.py speech_envelope (re-implemented to avoid importing DyaPlex)."""
    hop = int(round(rate / hz))
    frames = len(audio) // hop
    return np.sqrt((audio[: frames * hop].reshape(frames, hop) ** 2).mean(1) + 1e-12)


def landmarks_from_q(rig: Rig, q: np.ndarray) -> np.ndarray:
    """Skin landmarks for joint positions q [T, 27] by kinematics (no dynamics)."""
    out = np.zeros((len(q), len(rig.landmark_names), 3))
    for t in range(len(q)):
        rig.mj.mj_resetData(rig.model, rig.data)
        rig.data.qpos[rig.qadr] = q[t]
        rig.mj.mj_kinematics(rig.model, rig.data)
        out[t] = rig.skin_landmarks()
    return out


def motion_scores(rig: Rig, q20: np.ndarray, env20: np.ndarray) -> dict:
    """Same scores for any realized 20 Hz rig trajectory (DyaPlex's or A2F's)."""
    lm = landmarks_from_q(rig, q20)
    rest = landmarks_from_q(rig, np.zeros((1, 27)))[0]
    f = RT.rig_features(lm, rest, rig.landmark_names)
    span = np.maximum(np.abs(LOW), np.abs(HIGH))
    norm = q20 / span
    face = [CHANNELS.index(c) for c in CHANNELS if not c.startswith(("neck", "left_eye_", "right_eye_"))]
    n = min(len(env20), len(q20))
    lag, lag_r = best_lag(env20[:n], f[:n, 0], 20.0, 0.4)
    return {"jaw_speech_r": _r(env20[:n], q20[:n, CHANNELS.index("jaw_open")]),
            "aperture_speech_r": _r(env20[:n], f[:n, 0]), "aperture_best_lag_s": lag, "aperture_best_r": lag_r,
            "jaw_range_rad": float(np.ptp(q20[:, CHANNELS.index("jaw_open")])),
            "aperture_p99_mm": float(np.percentile(f[:, 0], 99) * 1e3),
            "face_motion_norm_std": float(norm[:, face].std(0).mean()),
            "jerk_norm_per_s3": float(np.abs(np.diff(norm[:, face], 3, axis=0)).mean() * 20 ** 3)}


def dyaplex_compare() -> dict:
    """A2F vs DyaPlex on DyaPlex's own e2e demo clip (P0217, 30-50 s), scored identically on the rig."""
    import soundfile as sf

    rig = Rig()
    audio, rate = sf.read(DYAPLEX_AGENT, dtype="float32")
    audio = audio.reshape(len(audio), -1)[:, 0]
    env20 = speech_envelope(audio, rate, 20.0)
    dy = np.load(RISHABH / "runs" / "dyaplex-e2e" / "rig" / "realized-motion.npz")
    out = {"clip": str(DYAPLEX_AGENT.relative_to(RISHABH)),
           "dyaplex_reported": json.loads((RISHABH / "runs/dyaplex-e2e/report.json").read_text())
           ["criteria"]["sim"]["jaw_open_correlates_with_agent_speech"],
           "dyaplex_realized": motion_scores(rig, dy["robot_q"].astype(float), env20), "a2f": {}}
    samples = load_audio(DYAPLEX_AGENT)
    for identity in ("Claire", "James", "Mark"):
        result = P.analyze(DYAPLEX_AGENT, identity)
        for method in P.METHODS:
            q = P.targets(result, method, rig)
            meas = rig.simulate(q, float(result["fps"]))["measured"]
            q20 = meas[: len(meas) // 3 * 3].reshape(-1, 3, 27).mean(1)  # 60 -> 20 Hz
            out["a2f"][f"{identity}|{method}"] = motion_scores(rig, q20, env20)
            print(identity, method, {k: round(v, 3) for k, v in out["a2f"][f"{identity}|{method}"].items()})
    print("dyaplex", {k: round(v, 3) for k, v in out["dyaplex_realized"].items()})
    return save("dyaplex_compare", out)


def seamless_identities() -> dict:
    """seamless_au for all three identities -> results/seamless_au_<identity>.json + a comparison."""
    out = {}
    for identity in ("Claire", "James", "Mark"):
        r = seamless_au(identity, name=f"seamless_au_{identity}")
        out[identity] = {k: v for k, v in r.items() if k != "au_r_speaking_mean"}
        out[identity]["mouth_au_r_mean"] = float(np.mean([r["au_r_speaking_mean"][a] for a in (
            "jaw_drop", "lower_lip_depressor", "upper_lip_raiser", "lip_puckerer", "lip_stretcher", "chin_raiser")]))
    print(json.dumps(out, indent=1))
    return save("seamless_identities", out)


def seamless_au(identity: str = "Claire", max_s: float = 120.0, name: str = "seamless_au") -> dict:
    """A2F vs measured human facial AUs on Seamless test speakers' own audio (real ground truth).

    For each participant: A2F on their own 16 kHz channel (first ``max_s`` s), ARKit -> the 16 AUs
    VERA uses (retarget.ARKIT_TO_AU), resampled to the teacher clock (30 Hz), and Pearson r against
    the measured AUs on frames where they speak (adaptive VAD) and the tracking is valid. Baseline:
    the speech envelope alone. A2F weights are absolute; human AUs are per-person normalized, so
    only correlations (not magnitudes) are compared.
    """
    import behavior as BH
    from speech_ai.human import AUS

    rows = {}
    for d in sorted(SEAMLESS_TEST.iterdir()):
        wav = d / "audio-16k.wav"
        if not wav.exists():
            continue
        z = np.load(d / "teacher.npz")
        samples = load_audio(wav)[: int(max_s * SR)]
        result = P.analyze(samples, identity, tag=f"seamless-{d.name}")
        t = z["time_s"]
        keep_t = t < len(samples) / SR
        t, human, valid = t[keep_t], z["human"][keep_t], z["human_valid"][keep_t] > 0
        a2f_t = np.arange(len(result["blendshapes"])) / float(result["fps"])
        a2f_aus = RT.arkit_to_human(result["blendshapes"])[:, 5:]
        a2f_on_t = np.column_stack([np.interp(t, a2f_t, a2f_aus[:, k]) for k in range(a2f_aus.shape[1])])
        jaw_on_t = np.interp(t, a2f_t, result["jaw"])
        _, active = BH.activity(samples)
        speak = active[np.minimum((t / 0.05).astype(int), len(active) - 1)] & valid
        listen = ~active[np.minimum((t / 0.05).astype(int), len(active) - 1)] & valid
        env = np.interp(t, np.arange(len(samples) // 800) * 0.05 + 0.025,
                        speech_envelope(samples, SR, 20.0)[: len(samples) // 800])
        row = {"speaking_fraction": float(speak.sum() / max(valid.sum(), 1)),
               "au_r_speaking": {a: _r(a2f_on_t[speak, k], human[speak, 5 + k]) for k, a in enumerate(AUS)},
               "a2f_jaw_vs_human_jaw_drop_r": _r(jaw_on_t[speak], human[speak, 5 + AUS.index("jaw_drop")]),
               "envelope_vs_human_jaw_drop_r": _r(env[speak], human[speak, 5 + AUS.index("jaw_drop")]),
               "envelope_vs_human_lower_lip_r": _r(env[speak], human[speak, 5 + AUS.index("lower_lip_depressor")]),
               "a2f_jaw_lag_vs_human_s": best_lag(human[valid, 5 + AUS.index("jaw_drop")], jaw_on_t[valid], 30.0, 0.5),
               "a2f_mouth_std_listening_over_speaking": float(jaw_on_t[listen].std() / max(jaw_on_t[speak].std(), 1e-9)),
               "human_jaw_std_listening_over_speaking": float(human[listen, 5 + AUS.index("jaw_drop")].std()
                                                              / max(human[speak, 5 + AUS.index("jaw_drop")].std(), 1e-9))}
        rows[d.name] = row
        print(d.name, f"speak {row['speaking_fraction']:.2f}", "jaw_drop r", round(row["au_r_speaking"]["jaw_drop"], 3),
              "A2F-jaw r", round(row["a2f_jaw_vs_human_jaw_drop_r"], 3), "envelope r", round(row["envelope_vs_human_jaw_drop_r"], 3),
              "lip_corner r", round(row["au_r_speaking"]["lip_corner_puller"], 3))
    summary = {"au_r_speaking_mean": {a: float(np.nanmean([r["au_r_speaking"][a] for r in rows.values()])) for a in AUS}}
    for k in ("a2f_jaw_vs_human_jaw_drop_r", "envelope_vs_human_jaw_drop_r", "envelope_vs_human_lower_lip_r",
              "a2f_mouth_std_listening_over_speaking", "human_jaw_std_listening_over_speaking"):
        summary[k] = float(np.nanmean([r[k] for r in rows.values()]))
    save(name, {"identity": identity, "max_s": max_s, "summary": summary, "participants": rows})
    return summary


def emotion_sweep() -> dict:
    """Each A2F emotion at 0.5 / 1.0 on neutral-content speech: what changes in A2F and on the rig."""
    rig = Rig()
    out = {}
    for wav, identity in ((STIM / "tts_daniel_gb.wav", "Claire"), (SAMPLES / "Mark_neutral.wav", "Mark")):
        base = P.analyze(wav, identity)
        samples = load_audio(wav)
        qb = P.targets(base, "landmark", rig)
        rb = rig.simulate(qb, 60.0)
        rest = rig.simulate(np.zeros((30, 27)), 60.0)["landmarks"][-1]
        fb = RT.rig_features(rb["landmarks"], rest, rig.landmark_names).mean(0)
        for emo in P.EMOTIONS:
            for level in (0.5, 1.0):
                r = P.analyze(wav, identity, f"{emo}:{level}")
                dw = r["blendshapes"].mean(0) - base["blendshapes"].mean(0)
                top = np.argsort(-np.abs(dw))[:5]
                q = P.targets(r, "landmark", rig)
                f = RT.rig_features(rig.simulate(q, 60.0)["landmarks"], rest, rig.landmark_names).mean(0)
                key = f"{wav.stem}|{identity}|{emo}|{level}"
                out[key] = {"a2f_top_changes": {ARKIT[i]: float(dw[i]) for i in top},
                            "a2f_feature_change_cm": dict(zip(RT.FEATURES, (r["features"].mean(0) - base["features"].mean(0)).round(4).tolist())),
                            "rig_feature_change_mm": dict(zip(RT.FEATURES, ((f - fb) * 1e3).round(3).tolist())),
                            "rig_change_norm_mm": float(np.linalg.norm(f - fb) * 1e3)}
                print(key, round(out[key]["rig_change_norm_mm"], 2), list(out[key]["a2f_top_changes"])[:3])
    # Are emotions distinguishable on the rig? nearest-centroid on mean rig features across the two clips.
    names = [k for k in out if k.endswith("|1.0")]
    return save("emotion_sweep", {"runs": out, "note": "rig = landmark retarget, measured skin landmarks"})


def robustness() -> dict:
    """A2F mouth activity on non-speech and degraded speech; does it stay still / track the right talker?"""
    clean = P.analyze(STIM / "tts_daniel_gb.wav", "Claire")
    out = {}
    def act(r, sl=slice(None)):
        return {"jaw_std_deg": float(np.degrees(r["jaw"][sl].std())), "jaw_p95_deg": float(np.degrees(np.percentile(r["jaw"][sl], 95))),
                "aperture_std_cm": float(r["features"][sl, 0].std()),
                "mouth_weight_mean": float(r["blendshapes"][sl][:, [ARKIT.index(n) for n in ARKIT if n.startswith(("mouth", "jaw"))]].mean())}
    out["clean_speech"] = act(clean)
    for name in ("silence", "white_noise", "pink_noise", "speech_snr10", "speech_snr0", "tts_whisper", "tts_eddy_fast",
                 "tts_eddy_slow", "tts_fred_us", "tts_flo_us"):
        r = P.analyze(STIM / f"{name}.wav", "Claire")
        out[name] = act(r)
        if name.startswith("speech_snr"):
            n = min(len(r["jaw"]), len(clean["jaw"]))
            out[name]["jaw_r_vs_clean"] = _r(r["jaw"][:n], clean["jaw"][:n])
            out[name]["blendshape_r_vs_clean"] = _r(r["blendshapes"][:n].ravel(), clean["blendshapes"][:n].ravel())
    r = P.analyze(STIM / "speech_pause_speech.wav", "Claire")
    fps = 60
    out["speech_pause_speech"] = {"speech": act(r, slice(0, 4 * fps)), "pause_4_6s": act(r, slice(int(4.3 * fps), 6 * fps)),
                                  "speech_again": act(r, slice(6 * fps, None))}
    r = P.analyze(STIM / "turns_with_bleed.wav", "Claire")
    own = int(len(load_audio(STIM / "tts_daniel_gb.wav")) / SR * fps)
    out["turns_with_bleed"] = {"own_speech": act(r, slice(0, own)), "partner_bleed_minus12dB": act(r, slice(own + fps, None))}
    r = P.analyze(STIM / "overlap_two_talkers.wav", "Claire")
    half = own // 2
    n = min(half, len(r["jaw"]) - half)
    out["overlap_two_talkers"] = {"alone": act(r, slice(0, half)), "overlapping": act(r, slice(half, own)),
                                  "jaw_r_vs_clean_during_overlap": _r(r["jaw"][half:own], clean["jaw"][half:own])}
    for k, v in out.items():
        print(k, json.dumps(v)[:200])
    return save("robustness", out)


def seeds(n: int = 5) -> dict:
    """Diffusion noise: how much does the same audio vary across seeds?"""
    runs = [P.analyze(STIM / "tts_daniel_gb.wav", "Claire", seed=s) for s in range(n)]
    jaw = np.array([r["jaw"] for r in runs]); bs = np.array([r["blendshapes"] for r in runs]); ft = np.array([r["features"] for r in runs])
    pair = lambda x: float(np.mean([_r(x[i].ravel(), x[j].ravel()) for i in range(n) for j in range(i + 1, n)]))  # noqa: E731
    out = {"seeds": n, "jaw_pairwise_r": pair(jaw), "blendshape_pairwise_r": pair(bs),
           "per_feature_pairwise_r": {f: pair(ft[:, :, k]) for k, f in enumerate(RT.FEATURES)},
           "across_seed_std_over_temporal_std": {f: float(ft[:, :, k].std(0).mean() / max(ft[:, :, k].std(1).mean(), 1e-9))
                                                 for k, f in enumerate(RT.FEATURES)},
           "eyes_pairwise_r": pair(np.array([r["eyes"] for r in runs]))}
    print(json.dumps(out, indent=1))
    return save("seeds", out)


def latency() -> dict:
    """Compute cost per 0.5 s window (CPU vs CoreML), real-time factor, memory, algorithmic lookahead."""
    import resource

    from a2f import Audio2Face3D, BlendshapeSolver, _SESSIONS

    samples = load_audio(STIM / "tts_daniel_gb.wav")
    out = {"window_s": 1.0, "stride_s": 0.5, "frames_per_window": 30, "fps": 60,
           "lookahead_s": {"min": 0.267, "max": 0.75, "note": "a frame at window-relative 0.25..0.733 s needs the audio up to 1.0 s"}}
    for provider in ("cpu", "coreml"):
        try:
            t0 = time.perf_counter()
            m = Audio2Face3D("Claire", provider=provider)
            load = time.perf_counter() - t0
            m.run_network(samples[:SR])  # warm-up
            raw, timing = m.run_network(samples)
            t1 = time.perf_counter(); res = m.postprocess(raw); post = time.perf_counter() - t1
            t1 = time.perf_counter(); BlendshapeSolver(m.dir, "Claire").solve(res.skin); solve = time.perf_counter() - t1
            out[provider] = {"load_s": load, **timing, "postprocess_ms_per_frame": 1e3 * post / len(raw),
                             "solve_ms_per_frame": 1e3 * solve / len(raw),
                             "end_to_end_rtf": (timing["network_s_total"] + post + solve) / timing["audio_s"]}
        except Exception as e:  # CoreML may refuse the graph; record it rather than hide it
            out[provider] = {"error": f"{type(e).__name__}: {e}"[:300]}
        _SESSIONS.clear()
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(json.dumps(out, indent=1))
    return save("latency", out)


def head_motion(max_s: float = 120.0) -> dict:
    """behavior.prosody_head vs the measured head motion of the same Seamless speakers (same audio)."""
    import behavior as BH

    rows = {}
    for d in sorted(SEAMLESS_TEST.iterdir()):
        if not (d / "audio-16k.wav").exists():
            continue
        samples = load_audio(d / "audio-16k.wav")[: int(max_s * SR)]
        z = np.load(d / "teacher.npz")
        t = z["time_s"]; keep = (t < len(samples) / SR) & (z["human_valid"] > 0)
        human = z["human"][keep, :3] * 30.0  # degrees (speech_ai.human HEAD_SCALE_DEG)
        gen = np.degrees(BH.prosody_head(samples, 30.0, int(len(samples) / SR * 30)))
        idx = np.minimum((t[keep] * 30).astype(int), len(gen) - 1)
        gen = gen[idx]
        _, active = BH.activity(samples)
        speak = active[np.minimum((t[keep] / 0.05).astype(int), len(active) - 1)]
        db = np.interp(t[keep], np.arange(len(samples) // 800) * 0.05, BH.activity(samples)[0][: len(samples) // 800])
        row = {}
        for name, x in (("human", human), ("generated", gen)):
            vel = np.abs(np.diff(x, axis=0)) * 30
            sp = np.abs(np.gradient(x[:, 1])) * 30
            row[name] = {"std_speak_deg": x[speak].std(0).round(2).tolist(), "std_listen_deg": x[~speak].std(0).round(2).tolist(),
                         "abs_vel_speak_deg_s": vel[speak[1:]].mean(0).round(2).tolist(),
                         "loudness_vs_pitch_speed_r": _r(np.convolve(db, np.ones(9) / 9, "same")[speak],
                                                         np.convolve(sp, np.ones(9) / 9, "same")[speak])}
        rows[d.name] = row
        print(d.name, json.dumps(row)[:230])
    summ = {who: {k: np.mean([r[who][k] for r in rows.values()], axis=0).round(3).tolist() for k in rows[next(iter(rows))][who]}
            for who in ("human", "generated")}
    print(json.dumps(summ, indent=1))
    return save("head_motion", {"summary": summ, "participants": rows,
                                "note": "rule-based component (behavior.py), not an NVIDIA output; A2F has no head motion"})


def causal_lowpass(q: np.ndarray, fps: float, hz: float) -> np.ndarray:
    """Critically damped 2nd-order causal low-pass (two cascaded one-pole filters at ``hz``)."""
    if not hz:
        return q
    a = 1 - np.exp(-2 * np.pi * hz / fps)
    y1, y2, out = q[0].copy(), q[0].copy(), np.empty_like(q)
    for t in range(len(q)):
        y1 += a * (q[t] - y1); y2 += a * (y1 - y2); out[t] = y2
    return out


def smoothing_sweep() -> dict:
    """Landmark retarget: temporal-regularization weight x causal low-pass -> fidelity, jerk, lag."""
    rig = Rig()
    clips = [(SAMPLES / "Claire_neutral.wav", "Claire", None), (SAMPLES / "Mark_joy.wav", "Mark", "joy:1"),
             (STIM / "tts_flo_us.wav", "Claire", None)]
    rest = rig.simulate(np.zeros((30, 27)), 60.0)["landmarks"][-1]
    rows = {}
    for smooth in (0.3, 1.0, 3.0):
        for hz in (0, 8, 5):
            agg = []
            for wav, identity, emo in clips:
                r = P.analyze(wav, identity, emo)
                q = causal_lowpass(P.targets(r, "landmark", rig, smooth=smooth), 60.0, hz)
                out = rig.simulate(q, 60.0)
                f = RT.rig_features(out["landmarks"], rest, rig.landmark_names)
                span = np.maximum(np.abs(LOW), np.abs(HIGH))
                norm = out["measured"] / span
                tr = np.nanmean([_r(r["features"][:, i], f[:, i]) for i in range(len(RT.FEATURES))])
                lag = best_lag(r["features"][:, 0], f[:, 0], 60.0, 0.3)[0]
                agg.append((tr, np.abs(np.diff(norm, 3, axis=0)).mean() * 60 ** 3, lag,
                            np.percentile(f[:, 0], 99) * 1e3))
            m = np.mean(agg, 0)
            rows[f"smooth{smooth}_lp{hz}"] = {"transfer_r_mean": float(m[0]), "jerk_norm_per_s3": float(m[1]),
                                              "aperture_lag_s": float(m[2]), "rig_aperture_p99_mm": float(m[3])}
            print(f"smooth {smooth} lowpass {hz}", {k: round(v, 3) for k, v in rows[f'smooth{smooth}_lp{hz}'].items()})
    return save("smoothing_sweep", rows)


def _label_png(text: str, width: int, path: Path) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import get_data_path

    font = ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 15)
    im = Image.new("RGBA", (width, 26), (0, 0, 0, 170))
    ImageDraw.Draw(im).text((8, 4), text, font=font, fill="white")
    im.save(path)
    return path


def _grid(panels: list[tuple[Path, str]], audio: Path, out: Path, cols: int, size: int) -> Path:
    args, filters = [], []
    for k, (video, label) in enumerate(panels):
        args += ["-i", str(video), "-i", str(_label_png(label, size, video.with_suffix(".png")))]
        filters.append(f"[{2 * k}:v][{2 * k + 1}:v]overlay=0:{size - 26}[p{k}]")
    n = len(panels)
    layout = "|".join(f"{'+'.join(['w0'] * (k % cols)) or '0'}_{'+'.join(['h0'] * (k // cols)) or '0'}" for k in range(n))
    filters.append("".join(f"[p{k}]" for k in range(n)) + f"xstack=inputs={n}:layout={layout}[v]")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args, "-i", str(audio), "-filter_complex", ";".join(filters),
                    "-map", "[v]", "-map", f"{2 * n}:a", "-c:v", "libx264", "-crf", "22", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", "-movflags", "+faststart", str(out)], check=True)
    return out


def demos(size: int = 400) -> dict:
    """Team-facing videos in outputs/demos: emotions, identities, failure cases (labels say what is shown)."""
    import behavior as BH

    rig, out = Rig(), HERE / "outputs" / "demos"
    out.mkdir(parents=True, exist_ok=True)
    made = {}

    def panel(wav, identity, emo, name, gated=None):
        samples = load_audio(wav) if gated is None else gated
        r = P.analyze(samples, identity, emo, tag=name)
        q = P.targets(r, "landmark", rig, head=BH.prosody_head(load_audio(wav), 60.0, len(r["blendshapes"])))
        q = BH.add_blinks(q, 60.0)
        path = out / "panels" / f"{name}.mp4"
        rig.simulate(q, 60.0, video=path, size=size)
        return path

    wav = STIM / "tts_daniel_gb.wav"
    emos = [(None, "neutral"), ("joy:1", "joy"), ("anger:1", "anger"), ("sadness:1", "sadness"),
            ("amazement:1", "amazement"), ("disgust:1", "disgust")]
    made["emotions"] = str(_grid([(panel(wav, "Claire", e, f"emotion-{n}"), f"A2F emotion input: {n}") for e, n in emos],
                                 wav, out / "emotions.mp4", 3, size))
    wav = SAMPLES / "Mark_neutral.wav"
    made["identities"] = str(_grid([(panel(wav, i, None, f"identity-{i}"), f"A2F identity: {i}") for i in ("Claire", "James", "Mark")],
                                   wav, out / "identities.mp4", 3, size))
    bleed = STIM / "turns_with_bleed.wav"
    own = load_audio(STIM / "tts_daniel_gb.wav")
    raw = load_audio(bleed)
    partner_only = np.concatenate([np.zeros(len(own) + SR), raw[len(own) + SR:]])
    gated = BH.gate_own_voice(raw, partner_only)
    made["partner_bleed"] = str(_grid([(panel(bleed, "Claire", None, "bleed-raw"), "raw mic: A2F mouths the partner (2nd half)"),
                                       (panel(bleed, "Claire", None, "bleed-gated", gated), "own-voice gated input")],
                                      bleed, out / "partner_bleed.mp4", 2, size))
    made["noise"] = str(_grid([(panel(STIM / "white_noise.wav", "Claire", None, "noise-white"), "white noise only: false mouth motion"),
                               (panel(STIM / "silence.wav", "Claire", None, "silence"), "silence: still face")],
                              STIM / "white_noise.wav", out / "noise_vs_silence.mp4", 2, size))
    print(json.dumps(made, indent=1))
    return made


def listening_eval(tol: float = 0.5, max_s: float = 240.0) -> dict:
    """behavior.listening_nods (partner audio -> nod times) vs the listener's measured nods, Seamless test pairs.

    Human nods: head-pitch dips >= 3 deg (prominence) lasting <= 1.2 s while the listener is silent.
    Baseline: the same number of nods at uniformly random times within the listener's silent frames.
    """
    import behavior as BH
    from scipy.signal import find_peaks

    rng = np.random.default_rng(0)
    dirs = {d.name: d for d in SEAMLESS_TEST.iterdir() if (d / "audio-16k.wav").exists()}
    pairs = {}
    for name in dirs:
        key = name.rsplit("_", 1)[0]
        pairs.setdefault(key, []).append(name)
    rows, tot = {}, np.zeros(4)
    for key, members in pairs.items():
        if len(members) != 2:
            continue
        for listener, speaker in (members, members[::-1]):
            z = np.load(dirs[listener] / "teacher.npz")
            t, valid = z["time_s"], z["human_valid"] > 0
            keep = (t < max_s) & valid
            pitch = z["human"][:, 1] * 30.0
            own = load_audio(dirs[listener] / "audio-16k.wav")[: int(max_s * SR)]
            partner = load_audio(dirs[speaker] / "audio-16k.wav")[: int(max_s * SR)]
            _, own_act = BH.activity(own)
            silent = ~own_act[np.minimum((t / 0.05).astype(int), len(own_act) - 1)] & keep
            peaks, props = find_peaks(-np.where(keep, pitch, np.nan).astype(float), prominence=3.0, width=(1, 36))
            human = t[peaks[silent[peaks]]]
            _, pred = BH.listening_nods(partner, 30.0, int(max_s * 30))
            pred = np.array([x for x in pred if x < max_s and silent[min(int(x * 30), len(silent) - 1)]])
            rand = np.sort(rng.choice(t[silent], size=len(pred), replace=False)) if len(pred) else np.array([])

            def score(times):
                hit = sum(np.any(np.abs(human - x) <= tol) for x in times)
                found = sum(np.any(np.abs(times - h) <= tol) for h in human) if len(times) else 0
                return hit, len(times), found, len(human)

            a, b = score(pred), score(rand)
            rows[listener] = {"human_nods": len(human), "predicted": len(pred), "precision": a[0] / max(a[1], 1),
                              "recall": a[2] / max(a[3], 1), "random_precision": b[0] / max(b[1], 1),
                              "random_recall": b[2] / max(b[3], 1), "listening_s": float(silent.sum() / 30)}
            tot += np.array([a[0], a[1], a[2], a[3]])
            print(listener, {k: round(v, 3) for k, v in rows[listener].items()})
    summary = {"precision": tot[0] / max(tot[1], 1), "recall": tot[2] / max(tot[3], 1),
               "random_precision_mean": float(np.mean([r["random_precision"] for r in rows.values()])),
               "random_recall_mean": float(np.mean([r["random_recall"] for r in rows.values()])), "tolerance_s": tol}
    print(summary)
    return save("listening_eval", {"summary": summary, "listeners": rows})


def capabilities() -> dict:
    """What A2F-3D v3.0 natively outputs (measured on the corpus) and what Samhita's rig can physically do."""
    from scipy.signal import find_peaks

    info = json.loads((P.MODEL_DIR / "network_info.json").read_text())
    blinks, minutes, eye_std = 0, 0.0, []
    for _, wav, identity, emo in corpus_items():
        r = P.analyze(wav, identity, emo)
        lid = r["features"][:, 7:9].mean(1)
        blinks += len(find_peaks(-lid, prominence=0.25)[0])  # a blink moves the A2F upper lid ~0.8-1.1 cm
        minutes += len(lid) / float(r["fps"]) / 60
        eye_std.append(r["eyes"].std(0).mean())
    silence = P.analyze(STIM / "silence.wav", "Claire")
    rig = Rig()
    base = rig.simulate(np.zeros((30, 27)), 60.0)["landmarks"][-1]
    table = {}
    for c, name in enumerate(CHANNELS):
        if name.startswith(("neck", "left_eye_", "right_eye_")):
            continue
        for end in (LOW[c], HIGH[c]):
            if abs(end) < 1e-9:
                continue
            q = np.zeros((45, 27)); q[:, c] = end
            lm = rig.simulate(q, 60.0)["landmarks"][-1]
            disp = np.linalg.norm(lm - base, axis=1) * 1e3
            table[f"{name}@{end:+.3f}"] = {n: round(float(v), 2) for n, v in zip(rig.landmark_names, disp) if v > 0.05}
    out = {"network_outputs": {"skin_vertex_coords": info["params"]["skin_size"], "tongue": info["params"]["tongue_size"],
                               "jaw_points_xyz": info["params"]["jaw_size"], "eye_angles": info["params"]["eyes_size"],
                               "head_pose": 0},
           "emotions": info["params"]["emotions"], "identities": info["params"]["identities"],
           "blinks_in_corpus": blinks, "corpus_minutes": round(minutes, 2),
           "silence_jaw_std_deg": float(np.degrees(silence["jaw"].std())),
           "eye_rotation_std_deg_mean": float(np.mean(eye_std)),
           "rig_landmark_displacement_mm_at_full_range": table}
    return save("capabilities", out)


def dyaplex_demo() -> Path:
    """DyaPlex's e2e conversation (agent + partner) rendered by DyaPlex and by A2F + behaviors, side by side."""
    import run as RUN

    out = HERE / "outputs" / "conversation"
    agent, partner = RISHABH / "runs/dyaplex-e2e/agent.wav", RISHABH / "runs/dyaplex-e2e/partner.wav"
    RUN.main([str(agent), "--partner", str(partner), "--identity", "James", "--blink", "--camera", "three_quarter",
              "--out", str(out)])
    ours = out / "agent-James-neutral-landmark.mp4"
    la = _label_png("DyaPlex (tiny e2e; this clip was in its overfit training set)", 720, out / "la.png")
    lb = _label_png("NVIDIA A2F-3D v3.0 (zero-shot) + head / blink / listening rules", 840, out / "lb.png")
    final = out / "dyaplex_vs_a2f.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(RISHABH / "runs/dyaplex-e2e/rig/rig.mp4"),
                    "-i", str(ours), "-i", str(la), "-i", str(lb), "-filter_complex",
                    "[0:v]fps=30,scale=720:480[a0];[a0][2:v]overlay=0:454[a];[1:v][3:v]overlay=0:454[b];[a][b]hstack=inputs=2[v]",
                    "-map", "[v]", "-map", "1:a", "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", "-movflags", "+faststart", str(final)], check=True)
    print(final)
    return final


def a2e_eval() -> dict:
    """Audio2Emotion v3.0 -> A2F -> rig: labels on NVIDIA's emotion-labeled clips, cost, rig effect.

    Rig effect: mean landmark-feature change (vs the neutral-input run of the same clip) of the
    A2E-driven run, compared with the run conditioned on the clip's true label at 1.0 (cosine).
    """
    import a2e as A2E

    rig = Rig()
    model = A2E.Audio2Emotion()
    rest = rig.simulate(np.zeros((30, 27)), 60.0)["landmarks"][-1]
    label_map = {"anger": "angry", "joy": "happy", "sadness": "sad", "neutral": "neutral", "outofbreath": None}
    rows = {}

    def rig_mean(r):
        return RT.rig_features(rig.simulate(P.targets(r, "landmark", rig), 60.0)["landmarks"], rest,
                               rig.landmark_names).mean(0)

    for clip in ("Claire_anger", "Claire_neutral", "Claire_sadness_16khz_20_sec", "Mark_anger", "Mark_joy",
                 "Mark_neutral", "Mark_sadness", "Mark_outofbreath"):
        wav, identity = SAMPLES / f"{clip}.wav", clip.split("_")[0]
        label = clip.split("_")[1]
        t0 = time.perf_counter()
        tr = model.track(load_audio(wav), tuple(P.EMOTIONS), 60.0, 10)
        a2e_s = time.perf_counter() - t0
        probs = tr["key_probs"].mean(0)
        top = model.emotions[int(np.argmax(probs))]
        neutral = P.analyze(wav, identity)
        driven = P.analyze(wav, identity, use_a2e=True)
        base = rig_mean(neutral)
        d_a2e = rig_mean(driven) - base
        row = {"label": label, "a2e_top": top, "a2e_probs": dict(zip(model.emotions, probs.round(3).tolist())),
               "correct": label_map[label] == top if label_map[label] else None,
               "a2f_emotion_mean": dict(zip(P.EMOTIONS, driven["emotion"].mean(0).round(3).tolist())),
               "a2e_seconds": a2e_s, "audio_seconds": len(load_audio(wav)) / SR,
               "rig_change_mm_a2e": float(np.linalg.norm(d_a2e) * 1e3)}
        if label in ("anger", "joy", "sadness", "outofbreath"):
            d_lab = rig_mean(P.analyze(wav, identity, f"{label}:1")) - base
            row["rig_change_mm_label"] = float(np.linalg.norm(d_lab) * 1e3)
            row["rig_direction_cosine_a2e_vs_label"] = float(d_a2e @ d_lab / (np.linalg.norm(d_a2e) * np.linalg.norm(d_lab) + 1e-12))
        rows[clip] = row
        print(clip, {k: v for k, v in row.items() if k not in ("a2e_probs", "a2f_emotion_mean")})
    judged = [r["correct"] for r in rows.values() if r["correct"] is not None]
    summary = {"top1_accuracy_on_labeled": float(np.mean(judged)), "n_labeled": len(judged),
               "a2e_realtime_factor": float(sum(r["a2e_seconds"] for r in rows.values()) / sum(r["audio_seconds"] for r in rows.values())),
               "mean_cosine_a2e_vs_label_on_rig": float(np.nanmean([r.get("rig_direction_cosine_a2e_vs_label", np.nan) for r in rows.values()]))}
    print(summary)
    return save("a2e_eval", {"summary": summary, "clips": rows,
                             "note": "NVIDIA sample clips; small set (8 clips). Labels are the clip names."})


def a2e_bias(max_s: float = 120.0) -> dict:
    """Which emotion A2E reports on everyday speech: neutral-text TTS voices and Seamless conversation."""
    import a2e as A2E

    model = A2E.Audio2Emotion()
    sets = {"tts_neutral_text": sorted(STIM.glob("tts_*.wav")),
            "seamless_conversation": sorted(d / "audio-16k.wav" for d in SEAMLESS_TEST.iterdir() if (d / "audio-16k.wav").exists())}
    out = {}
    for name, files in sets.items():
        tops, strength = [], []
        for f in files:
            audio = load_audio(f)[: int(max_s * SR)]
            tr = model.track(audio, tuple(P.EMOTIONS), 30.0, int(len(audio) / SR * 30))
            tops += [model.emotions[i] for i in tr["key_probs"].argmax(1)]
            strength.append(tr["emotion"].max(1).mean())
        counts = {e: tops.count(e) / len(tops) for e in model.emotions}
        out[name] = {"files": len(files), "inferences": len(tops), "top_emotion_share": counts,
                     "mean_strongest_a2f_emotion": float(np.mean(strength))}
        print(name, {k: round(v, 2) for k, v in counts.items()}, round(float(np.mean(strength)), 3))
    return save("a2e_bias", out)


def a2e_logits() -> dict:
    """Cache raw A2E logits: RAVDESS (labeled, one centered window per clip), Seamless dev + test
    conversation (every 2 s, with the speaker's measured AUs), neutral-text TTS."""
    import a2e as A2E
    import emotion as EM

    model = A2E.Audio2Emotion()
    out = {"ravdess": str(EM.extract_ravdess(model))}
    dev = RISHABH / "data" / "seamless-motion" / "naturalistic-dev"
    for name, root in (("seamless_test", SEAMLESS_TEST), ("seamless_dev", dev)):
        folders = sorted(d for d in root.iterdir() if (d / "audio-16k.wav").exists() and (d / "teacher.npz").exists())
        out[name] = str(EM.extract_conversation(model, folders, name))
    from a2f import load_audio
    tts = sorted(STIM.glob("tts_*.wav"))
    z = []
    for f in tts:
        audio = load_audio(f)
        for s in range(0, max(1, len(audio) - model.buffer_len // 2), 2 * SR):
            w = audio[s:s + model.buffer_len]
            z.append(np.asarray(model.session.run(None, {model.input_name: EM.centered_window(w, model.buffer_len)[None]})[0]).reshape(-1))
    np.savez(EM.CACHE / "tts.npz", logits=np.array(z, np.float32))
    out["tts"] = str(EM.CACHE / "tts.npz")
    return out


def a2e_calibration() -> dict:
    """A2E on labeled acted speech (RAVDESS) and real conversation: raw behaviour, SDK settings, and a
    bias + temperature calibration fit on actors 1-12, tested on actors 13-24 and on conversation."""
    import emotion as EM

    d = np.load(EM.CACHE / "ravdess.npz")
    names = np.array([EM.RAVDESS_CODES[int(e)] for e in d["emotion"]])
    mask, labels = EM.ravdess_labels(d)
    z, actor = d["logits"], d["actor"]
    train, test = mask & (actor <= 12), mask & (actor > 12)
    out = {"data": {"clips": int(len(z)), "scored_clips": int(mask.sum()), "train_actors": "1-12", "test_actors": "13-24",
                    "classes": {e: int((labels[mask] == i).sum()) for i, e in enumerate(EM.A2E_EMOTIONS)}}}
    raw = EM.Calibration.identity()
    cal = EM.fit_calibration(z[train], labels[train])
    gate_sweep = []
    conv_z = [np.load(EM.CACHE / f"{n}.npz") for n in ("seamless_dev",) if (EM.CACHE / f"{n}.npz").exists()]
    conv_z = np.concatenate([c["logits"][c["voice"] > 0.3] for c in conv_z]) if conv_z else None
    for g in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):   # chosen on train actors + dev conversation, not test
        c = EM.Calibration(cal.bias, cal.temperature, g)
        row = {"gate": g, **EM.face_effect(z[train], labels[train], names[train], calibration=c)}
        if conv_z is not None:
            row["dev_conversation_total_emotion"] = float(EM.a2f_weights(conv_z, calibration=c).sum(1).mean())
        gate_sweep.append(row)
    out["gate_sweep_train_actors"] = gate_sweep
    cal.gate = 0.5   # knee: spurious emotion on neutral speech halves, correct-emotion signal drops ~10%
    cal_t = EM.fit_calibration(z[train], labels[train], fit_temperature=False)
    out["calibration"] = cal.to_json()
    out["calibration_bias_only"] = cal_t.to_json()
    nogate = EM.Calibration(cal.bias, cal.temperature, 0.0)
    for name, c in (("raw", raw), ("calibrated", cal), ("calibrated_no_gate", nogate), ("bias_only", cal_t)):
        out[f"ravdess_test_{name}"] = EM.scores(EM.softmax(c.apply(z[test])), labels[test])
        allsplit = test | (~mask & (actor > 12))
        p = EM.softmax(c.apply(z[allsplit])).argmax(1)
        out[f"ravdess_test_{name}"]["sad_share_by_true_emotion"] = {
            n: float((p[names[allsplit] == n] == EM.A2E_EMOTIONS.index("sad")).mean()) for n in EM.RAVDESS_CODES.values()}
        out[f"ravdess_test_{name}"]["face_effect"] = EM.face_effect(z[test], labels[test], names[test], calibration=c)
    sweep = []
    for contrast in (0.5, 1.0, 2.0):
        for max_e in (1, 2, 3, 6):
            for cname, c in (("raw", raw), ("calibrated", cal)):
                sweep.append({"contrast": contrast, "max_emotions": max_e, "calibration": cname,
                              **EM.face_effect(z[test], labels[test], names[test], contrast=contrast, max_emotions=max_e,
                                               calibration=c)})
    out["sdk_settings_sweep_test_actors"] = sweep
    conv = {}
    for name in ("seamless_test", "seamless_dev", "tts"):
        f = EM.CACHE / f"{name}.npz"
        if not f.exists():
            continue
        c_d = np.load(f)
        zz = c_d["logits"]
        speech = c_d["voice"] > 0.3 if "voice" in c_d.files else np.ones(len(zz), bool)
        row = {"inferences": int(len(zz)), "speech_inferences": int(speech.sum())}
        for cname, c in (("raw", raw), ("calibrated", cal)):
            p = EM.softmax(c.apply(zz[speech]))
            top = p.argmax(1)
            w = EM.a2f_weights(zz[speech], calibration=c)
            row[cname] = {"top_share": {e: float((top == i).mean()) for i, e in enumerate(EM.A2E_EMOTIONS)},
                          "mean_a2f_weight": {e: float(w[:, i].mean()) for i, e in enumerate(EM.A2E_EMOTIONS) if e != "neutral"},
                          "mean_total_a2f_emotion": float(w.sum(1).mean())}
            if "au" in c_d.files:
                au = c_d["au"][speech]
                names_au = [str(a) for a in c_d["au_names"]]
                ok = ~np.isnan(au).any(1)
                smile = au[ok][:, [names_au.index(n) for n in names_au if n in ("lip_corner_puller", "cheek_raiser")]].mean(1)
                corr = {}
                for e in ("happy", "sad", "angry"):
                    pe = p[ok, EM.A2E_EMOTIONS.index(e)]
                    corr[e] = {a: float(np.corrcoef(pe, au[ok][:, k])[0, 1]) for k, a in enumerate(names_au)}
                row[cname]["corr_with_own_measured_aus"] = corr
                row[cname]["happy_vs_smile_r"] = float(np.corrcoef(p[ok, EM.A2E_EMOTIONS.index("happy")], smile)[0, 1])
        conv[name] = row
    out["conversation"] = conv
    summary = {k: {m: out[f"ravdess_test_{k}"][m] for m in ("accuracy", "balanced_accuracy", "nll")}
               for k in ("raw", "calibrated", "calibrated_no_gate", "bias_only")}
    summary["face_effect_test_actors"] = {k: out[f"ravdess_test_{k}"]["face_effect"] for k in ("raw", "calibrated_no_gate", "calibrated")}
    summary["sad_share_seamless"] = {k: conv.get("seamless_test", {}).get(k, {}).get("top_share", {}).get("sad")
                                     for k in ("raw", "calibrated")}
    out["summary"] = summary
    print(json.dumps(summary, indent=1))
    return save("a2e_calibration", out)


def _listener_rows(name: str, cal) -> dict:
    """Paired 3.75 s windows where one participant speaks (voice > 0.3) and the other is silent (< 0.1):
    partner's A2E probabilities (raw and calibrated), partner's and listener's measured AUs."""
    import emotion as EM

    d = np.load(EM.CACHE / f"{name}.npz")
    speakers = [str(s) for s in d["speakers"]]
    au_names = [str(a) for a in d["au_names"]]
    by = {}
    for i, s in enumerate(speakers):
        m = d["speaker"] == i
        by[s] = {"t": np.round(d["time"][m], 3), "z": d["logits"][m], "au": d["au"][m], "voice": d["voice"][m]}
    rows = {k: [] for k in ("p_raw", "p_cal", "partner_au", "listener_au", "listener", "partner_voice", "partner_db")}
    for s in speakers:
        key = s.rsplit("_", 1)[0]
        others = [o for o in speakers if o != s and o.rsplit("_", 1)[0] == key]
        if len(others) != 1:
            continue
        L, S = by[s], by[others[0]]
        common, li, si = np.intersect1d(L["t"], S["t"], return_indices=True)
        ok = (S["voice"][si] > 0.3) & (L["voice"][li] < 0.1) & ~np.isnan(L["au"][li]).any(1) & ~np.isnan(S["au"][si]).any(1)
        li, si = li[ok], si[ok]
        rows["p_raw"].append(EM.softmax(S["z"][si]))
        rows["p_cal"].append(EM.softmax(cal.apply(S["z"][si])))
        rows["partner_au"].append(S["au"][si])
        rows["listener_au"].append(L["au"][li])
        rows["listener"] += [s] * len(li)
        rows["partner_voice"].append(S["voice"][si])
        rows["partner_db"].append(_window_db(others[0], S["t"][si]))
    out = {k: (np.concatenate(v) if k != "listener" else np.array(v)) for k, v in rows.items()}
    out["au_names"] = au_names
    return out


def _window_db(participant: str, times: np.ndarray, half_s: float = 1.875) -> np.ndarray:
    """Mean and 90th-percentile 50 ms frame level (dBFS) of a participant's audio in each A2E window."""
    folder = next((RISHABH / "data" / "seamless-motion").glob(f"*/{participant}"))
    audio = load_audio(folder / "audio-16k.wav")
    hop = int(0.05 * SR)
    n = len(audio) // hop
    db = 10 * np.log10(np.mean(audio[: n * hop].reshape(n, hop).astype(np.float64) ** 2, 1) + 1e-10)
    out = []
    for t in times:
        seg = db[max(0, int((t - half_s) / 0.05)):int((t + half_s) / 0.05)]
        out.append([seg.mean(), np.percentile(seg, 90)] if len(seg) else [np.nan, np.nan])
    return np.array(out, np.float32)


def _cluster_bootstrap_r(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0) -> list:
    """95% interval of corr(a, b) resampling whole listeners."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    idx = {g: np.nonzero(groups == g)[0] for g in ids}
    rs = []
    for _ in range(n):
        take = np.concatenate([idx[g] for g in rng.choice(ids, len(ids))])
        if np.std(a[take]) > 0 and np.std(b[take]) > 0:
            rs.append(np.corrcoef(a[take], b[take])[0, 1])
    return [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]


def _center(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64).copy()
    for g in np.unique(groups):
        x[groups == g] -= x[groups == g].mean(0)
    return x


def listening_face() -> dict:
    """Does the partner's speech emotion (A2E) predict the silent listener's facial expression?

    Real ground truth: Seamless listeners' measured AUs while the partner talks. Within-listener
    centered (each person's own baseline removed), fit on dev listeners, scored on held-out test
    listeners. Reference: the partner's own measured face (facial mimicry), loudness-free.
    """
    import emotion as EM

    res = json.loads((RESULTS / "a2e_calibration.json").read_text())
    cal = EM.Calibration(np.array(res["calibration"]["bias"], np.float32), res["calibration"]["temperature"])
    dev = _listener_rows("seamless_dev", cal)
    parts = [_listener_rows(n, cal) for n in ("seamless_test", "seamless_test2") if (EM.CACHE / f"{n}.npz").exists()]
    test = {k: (np.concatenate([p[k] for p in parts]) if k != "au_names" else parts[0][k]) for k in parts[0]}
    for d in (dev, test):
        d["loudness"] = np.column_stack([d["partner_db"], d["partner_voice"]])
        d["p_cal_loud"] = np.column_stack([d["p_cal"], d["loudness"]])
    names = dev["au_names"]
    smile_idx = [names.index("lip_corner_puller"), names.index("cheek_raiser")]
    out = {"windows": {"dev": int(len(dev["listener"])), "test": int(len(test["listener"])),
                       "dev_listeners": int(len(set(dev["listener"]))), "test_listeners": int(len(set(test["listener"])))}}

    def fit_eval(xkey, lam=1.0):
        Xd, Yd = _center(dev[xkey], dev["listener"]), _center(dev["listener_au"], dev["listener"])
        Xt, Yt = _center(test[xkey], test["listener"]), _center(test["listener_au"], test["listener"])
        W = np.linalg.solve(Xd.T @ Xd + lam * np.eye(Xd.shape[1]), Xd.T @ Yd)
        pred = Xt @ W
        r = {a: float(np.corrcoef(pred[:, k], Yt[:, k])[0, 1]) for k, a in enumerate(names)}
        ps, ys = pred[:, smile_idx].mean(1), Yt[:, smile_idx].mean(1)
        smile_r = float(np.corrcoef(ps, ys)[0, 1])
        return {"per_au_r": r, "smile_r": smile_r, "smile_r_95ci_by_listener": _cluster_bootstrap_r(ps, ys, test["listener"]),
                "mean_r": float(np.nanmean(list(r.values())))}, W

    out["partner_a2e_raw"], _ = fit_eval("p_raw")
    out["partner_a2e_calibrated"], W = fit_eval("p_cal")
    out["partner_measured_face"], _ = fit_eval("partner_au")
    out["partner_loudness_only"], _ = fit_eval("loudness")
    out["partner_a2e_calibrated_plus_loudness"], _ = fit_eval("p_cal_loud")
    # single interpretable link: partner P(happy) -> listener smile, within listener, test split
    for split, d in (("dev", dev), ("test", test)):
        ph = _center(d["p_cal"][:, [EM.A2E_EMOTIONS.index("happy")]], d["listener"])[:, 0]
        sm = _center(d["listener_au"][:, smile_idx].mean(1, keepdims=True), d["listener"])[:, 0]
        psm = _center(d["partner_au"][:, smile_idx].mean(1, keepdims=True), d["listener"])[:, 0]
        out[f"{split}_happy_to_listener_smile"] = {
            "r": float(np.corrcoef(ph, sm)[0, 1]), "slope_au_per_prob": float(np.polyfit(ph, sm, 1)[0]),
            "partner_smile_to_listener_smile_r": float(np.corrcoef(psm, sm)[0, 1]),
            "partner_happy_to_partner_smile_r": float(np.corrcoef(ph, psm)[0, 1])}
    out["summary_smile_r_test"] = {k: [round(out[k]["smile_r"], 3)] + [round(x, 3) for x in out[k]["smile_r_95ci_by_listener"]]
                                   for k in ("partner_a2e_raw", "partner_a2e_calibrated", "partner_loudness_only",
                                             "partner_a2e_calibrated_plus_loudness", "partner_measured_face")}
    out["ridge_weights_calibrated"] = {"rows_a2e": list(EM.A2E_EMOTIONS), "cols_au": names, "W": W.round(4).tolist()}
    print(json.dumps({k: v for k, v in out.items() if k != "ridge_weights_calibrated" and "per_au" not in str(v)[:20]},
                     indent=1, default=str)[:3000])
    return save("listening_face", out)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
