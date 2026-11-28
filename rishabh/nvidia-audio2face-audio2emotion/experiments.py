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


def rig_metrics(rig: Rig, result: dict, q: np.ndarray, samples: np.ndarray, video=None, audio=None, **sim) -> dict:
    fps = float(result["fps"])
    out = rig.simulate(q, fps, video=video, audio=audio, **sim)
    meas, lm = out["measured"], out["landmarks"]
    rest = lm[0] if np.allclose(q[0], 0) else rig.simulate(np.zeros((30, 27)), fps)["landmarks"][-1]
    rf = RT.rig_features(lm, rest, rig.landmark_names)
    af = result["features"]
    env = envelope(samples, fps, len(q))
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
    """Identical to rishabh/dyaplex/data.py speech_envelope (re-implemented to avoid importing DyaPlex)."""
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


def seamless_au(identity: str = "Claire", max_s: float = 120.0) -> dict:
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
    return save("seamless_au", {"identity": identity, "max_s": max_s, "summary": summary, "participants": rows})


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


if __name__ == "__main__":
    globals()[sys.argv[1]]()
