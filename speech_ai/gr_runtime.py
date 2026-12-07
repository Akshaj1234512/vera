"""The page-3 loop: conversational inputs -> G -> actuator commands -> measured state.

One loop (``run_session``) serves both offline replay of a prepared stream and the
live path, where teacher motion, PersonaPlex states and audio features arrive
over time. Any robot that implements ``RobotInterface`` can be driven; this repo
ships the MuJoCo adapter in ``simulate.py`` and a kinematic test adapter here.
"""

from abc import ABC, abstractmethod
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .audio import FEATURE_NAMES, FRAME_S, normalized
from .gr_data import (STATES_MAX_AGE_S, TEACHER_MAX_AGE_S, TimedSource, align, file_digest,
                      load_stream, window_at)
from .gr_model import CHANNELS, HUMAN_DIM, SCALE, STEPS, capability, constrain_motion, normalized_limits
from .gr_train import load_models
from .human import RETARGET_NORM

# Live audio frames come from another process with scheduling jitter; allow two frames of age.
AUDIO_MAX_AGE_S = 0.1


# --------------------------------------------------------------------------- #
# Robot interface
# --------------------------------------------------------------------------- #
class RobotInterface(ABC):
    """What G needs from any embodiment, in the eight-channel joint space (radians).

    A hardware adapter must: map each channel to its actuators (``eye_yaw`` drives
    both eyes), read encoder position and velocity in radians and rad/s at chunk
    boundaries, accept position targets at 20 Hz, and enforce its own firmware
    limits. Calibration (enabled, min, max, max speed) is passed separately.
    """

    @abstractmethod
    def state(self) -> np.ndarray:
        """Measured [2, 8] position (rad) and velocity (rad/s)."""

    @abstractmethod
    def command(self, target_q: np.ndarray) -> None:
        """Set an [8] position target to be reached by the end of the current 50 ms frame."""

    @abstractmethod
    def advance(self, seconds: float) -> None:
        """Let time pass: step physics, or wait on the wall clock for hardware."""

    def close(self) -> dict:
        return {}


class KinematicRobot(RobotInterface):
    """Test adapter: first-order tracking with per-channel speed limits, no physics."""

    def __init__(self, limits: np.ndarray, lag: float = 0.6):
        self.limits = limits
        self.lag = lag
        self.position = np.zeros(len(CHANNELS))
        self.velocity = np.zeros(len(CHANNELS))
        self.target = np.zeros(len(CHANNELS))

    def state(self) -> np.ndarray:
        return np.stack([self.position, self.velocity]).astype(np.float32)

    def command(self, target_q: np.ndarray) -> None:
        self.target = np.asarray(target_q, dtype=float)

    def advance(self, seconds: float) -> None:
        step = np.clip((self.target - self.position) * self.lag, -self.limits[:, 3] * seconds,
                       self.limits[:, 3] * seconds)
        self.velocity = step / seconds
        self.position = self.position + step


# --------------------------------------------------------------------------- #
# Inputs available at a chunk boundary
# --------------------------------------------------------------------------- #
class StreamInputs:
    """A prepared 20 Hz stream (gr-prepare output). Alignment was done offline."""

    def __init__(self, path: Path):
        self.time_s, self.human, self.context = load_stream(path)

    def window(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return window_at(self.human, self.context, index)


class LiveInputs:
    """Buffers samples as they arrive; a boundary only sees what arrived by then.

    ``push_*`` take the sample timestamp on the common recording clock and the
    arrival time on the same clock. For each history frame, the latest teacher
    sample with time <= frame time, arrival <= boundary and age <= 150 ms is used.
    """

    def __init__(self, frames: int, state_dim: int | None):
        self.frames = frames
        self.time_s = np.round(np.arange(1, frames + 1) * FRAME_S, 6)
        self.state_dim = state_dim
        self.buffers = {"teacher": [], "audio": [], "states": []}
        self.widths = {"teacher": HUMAN_DIM, "audio": len(FEATURE_NAMES), "states": state_dim}
        import threading
        self.lock = threading.Lock()
        # What G actually saw, per frame; written as the session's stream.npz.
        self.seen_human = np.zeros((frames, HUMAN_DIM), dtype=np.float32)
        self.seen_valid = np.zeros(frames, dtype=np.float32)
        width = len(FEATURE_NAMES) + (state_dim + 1 if state_dim else 0)
        self.seen_context = np.zeros((frames, width), dtype=np.float32)

    def push(self, name: str, time_s: float, arrival_s: float, values: np.ndarray, valid: bool = True) -> None:
        values = np.asarray(values, dtype=np.float32)
        if name not in self.buffers or not self.widths[name]:
            raise ValueError(f"{name}: not an input of this session")
        if values.shape != (self.widths[name],) or not np.isfinite(values).all():
            raise ValueError(f"{name}: expected {self.widths[name]} finite values")
        with self.lock:
            buffer = self.buffers[name]
            if buffer and (time_s <= buffer[-1][0] or arrival_s < buffer[-1][1]):
                raise ValueError(f"{name}: samples must arrive in timestamp order")
            if arrival_s < time_s - 1e-9:
                raise ValueError(f"{name}: a sample cannot arrive before its timestamp")
            buffer.append((time_s, arrival_s, values, bool(valid)))

    def _source(self, name: str, width: int) -> TimedSource | None:
        with self.lock:
            rows = list(self.buffers[name])
        if not rows:
            return None
        return TimedSource(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
                           np.stack([r[2] for r in rows]).reshape(len(rows), width),
                           np.array([r[3] for r in rows]))

    def _aligned(self, name, width, query, deadline, max_age):
        source = self._source(name, width)
        if source is None:
            return np.zeros((len(query), width), dtype=np.float32), np.zeros(len(query), dtype=bool)
        values, observed, _ = align(source, query, max_age, deadline=deadline)
        return values, observed

    def window(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        boundary = index * FRAME_S
        start = max(0, index - STEPS)
        frames = np.arange(start, index)
        query = self.time_s[frames]
        human, valid = self._aligned("teacher", HUMAN_DIM, query, boundary, TEACHER_MAX_AGE_S)
        self.seen_human[frames], self.seen_valid[frames] = human * valid[:, None], valid
        if index:
            last = np.array([self.time_s[index - 1]])
            audio, heard = self._aligned("audio", len(FEATURE_NAMES), last, boundary, AUDIO_MAX_AGE_S)
            context = [normalized(audio) * heard[:, None]]
            if self.state_dim:
                states, available = self._aligned("states", self.state_dim, last, boundary, STATES_MAX_AGE_S)
                context.append(np.column_stack([states, available]))
            self.seen_context[index - 1] = np.concatenate(context, axis=1)[0]
        stacked = np.column_stack([self.seen_human, self.seen_valid]).astype(np.float32)
        return window_at(stacked, self.seen_context, index)

    def save_stream(self, path: Path, frames: int | None = None) -> None:
        """What G actually saw, per frame, in the gr-prepare stream format."""
        frames = self.frames if frames is None else frames
        with path.open("wb") as file:
            np.savez_compressed(file, time_s=self.time_s[:frames], human=self.seen_human[:frames],
                                human_valid=self.seen_valid[:frames], context=self.seen_context[:frames])


class FileFeed:
    """Replays recorded sources into ``LiveInputs`` as their arrival times pass."""

    def __init__(self, inputs: LiveInputs, sources: dict[str, TimedSource]):
        self.inputs, self.sources = inputs, sources
        self.cursor = dict.fromkeys(sources, 0)

    def deliver(self, now: float) -> None:
        for name, source in self.sources.items():
            while self.cursor[name] < len(source.time_s) and source.arrival_s[self.cursor[name]] <= now + 1e-9:
                k = self.cursor[name]
                self.inputs.push(name, float(source.time_s[k]), float(source.arrival_s[k]),
                                 source.values[k], bool(source.valid[k]))
                self.cursor[name] += 1


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
class GPolicy:
    name = "g"

    def __init__(self, generator: Path, observer: Path | None = None):
        self.g, self.r, self.metadata = load_models(generator, observer)
        self.name = self.metadata["model"]
        self.context_dim = self.metadata["context_dim"]
        self.digest = file_digest(generator)

    def __call__(self, history, context, limits, state):
        return self.g(history, context, limits, state)


class ProjectedPolicy:
    """Baseline "projected DyaPlex": retarget each teacher frame onto the rig as it arrives.

    Streams at 20 Hz with one frame (50 ms) of latency: at frame k it commands the fixed
    retarget (human.RETARGET) of the newest teacher frame, limited by the capability
    descriptor from the measured position. Disabled joints simply drop out; there is no
    substitution. This is what driving the robot directly from DyaPlex would do.
    """
    name = "projected-dyaplex"
    streaming = True
    r = None
    context_dim = None
    digest = None
    metadata = {"labels": None}

    def __init__(self):
        self.retarget = torch.from_numpy(RETARGET_NORM)

    def frame(self, history: np.ndarray, limits: torch.Tensor, position: np.ndarray) -> np.ndarray:
        valid = np.flatnonzero(history[:, -1] > 0.5)
        human = torch.from_numpy(history[valid[-1], :-1]) if len(valid) else torch.zeros(HUMAN_DIM)
        target = (human @ self.retarget)[None, None]
        return constrain_motion(target, limits, torch.from_numpy(position / SCALE)[None])[0, 0].numpy() * SCALE

    def __call__(self, history, context, limits, state):
        """Chunk form (used by tests and offline scoring): hold the newest retargeted frame."""
        from .gr_model import hold_last_valid
        target = (hold_last_valid(history) @ self.retarget)[:, None].expand(-1, STEPS, -1)
        return constrain_motion(target, limits, state[:, 0])


# --------------------------------------------------------------------------- #
# The chunk loop
# --------------------------------------------------------------------------- #
class Session:
    def __init__(self, policy, inputs, frames: int, limits: np.ndarray, observer=None, labels=None,
                 replan: int = STEPS, direct: tuple[str, ...] = (), ensemble: float | None = None):
        self.policy, self.inputs, self.frames, self.limits = policy, inputs, frames, limits
        # ensemble: temporal ensembling of overlapping plans (ACT-style). Each frame's command is the
        # weighted mean of every recent plan's prediction for that frame, weight exp(-ensemble * age),
        # age = frames since that plan was made. None = execute only the newest plan.
        self.ensemble = ensemble
        self.plans: list[tuple[int, np.ndarray]] = []
        if not 1 <= replan <= STEPS:
            raise ValueError(f"replan must be 1..{STEPS} frames")
        # replan: frames between G calls (10 = Rishabh's 500 ms chunks; 1 = every 50 ms,
        # executing only the first step of each plan). direct: channels that bypass G and
        # follow the streaming retarget of the newest teacher frame every 50 ms.
        self.replan = replan
        self.direct = np.array([CHANNELS.index(c) for c in direct], dtype=int)
        self.direct_policy = ProjectedPolicy() if len(self.direct) else None
        self.limit_tensor = torch.from_numpy(normalized_limits(limits)[None])
        self.observer, self.labels = observer, labels
        self.measured = np.zeros((frames, len(CHANNELS)), dtype=np.float32)
        self.reference = np.zeros((frames, len(CHANNELS)), dtype=np.float32)
        self.commanded = np.zeros((frames, len(CHANNELS)), dtype=np.float32)
        self.chunks = []
        self.aborted = None

    @torch.inference_mode()
    def plan(self, index: int, state: np.ndarray) -> np.ndarray:
        count = min(STEPS, self.frames - index)
        history, context = self.inputs.window(index)
        started = perf_counter()
        if index == 0 or not history[:, -1].any():
            # Cold start or no teacher motion in the last 500 ms: ease toward neutral.
            fallback = "cold_start" if index == 0 else "no_teacher_motion"
            target = constrain_motion(torch.zeros(1, STEPS, len(CHANNELS)), self.limit_tensor,
                                      torch.from_numpy(state[None, 0] / SCALE))[0].numpy()
        else:
            fallback = None
            target = self.policy(torch.from_numpy(history[None]), torch.from_numpy(context[None]),
                                 self.limit_tensor, torch.from_numpy((state / SCALE)[None]))[0].numpy()
        self.chunks.append({"start_s": round(index * FRAME_S, 6), "initial_state_q": state.tolist(),
                            "inference_ms": round((perf_counter() - started) * 1000, 3),
                            "teacher_frames_valid": int(history[:, -1].sum()), "fallback": fallback,
                            "context": context})
        return target[:count] * SCALE

    def truncate(self, frames: int, reason: str) -> None:
        self.aborted = {"at_frame": frames, "at_s": round(frames * FRAME_S, 3), "reason": reason}
        self.frames = frames
        self.measured, self.commanded = self.measured[:frames], self.commanded[:frames]
        self.reference = self.reference[:frames]
        self.chunks = [chunk for chunk in self.chunks if round(chunk["start_s"] / FRAME_S) < frames]

    @torch.inference_mode()
    def score(self, completed_frames: int | None = None) -> None:
        """R scores the motion the robot actually reached, once each chunk is complete."""
        completed_frames = self.frames if completed_frames is None else completed_frames
        for chunk in self.chunks:
            if "r_probabilities_on_realized_motion" in chunk:
                continue
            index = round(chunk["start_s"] / FRAME_S)
            if index + STEPS > completed_frames and completed_frames < self.frames:
                continue
            motion = self.measured[index:index + STEPS]
            if self.observer is None or len(motion) < STEPS or chunk["fallback"] == "cold_start":
                chunk["r_probabilities_on_realized_motion"] = None
                continue
            logits = self.observer(torch.from_numpy((motion / SCALE)[None]),
                                   torch.from_numpy(chunk["context"][None]), self.limit_tensor)
            chunk["r_probabilities_on_realized_motion"] = dict(zip(self.labels, logits[0].softmax(0).tolist()))


class RobotFeedbackLost(RuntimeError):
    """Measured state stopped arriving; the loop must not keep planning blind."""


def run_session(session: Session, robot: RobotInterface, feed: FileFeed | None = None,
                on_frame=None, pacer=None) -> None:
    """Plan at each 500 ms boundary from measured state; command and measure at 20 Hz.

    With a ``pacer`` the loop runs on the wall clock (live). If the robot stops
    reporting state, the robot is told to hold, and the session is cut at the last
    complete frame and marked aborted.
    """
    target = None
    index = 0
    try:
        for index in range(session.frames):
            boundary = index * FRAME_S
            late = pacer.wait(boundary) if pacer is not None else 0.0
            if feed is not None:
                feed.deliver(boundary)
            streaming = getattr(session.policy, "streaming", False)
            if index % session.replan == 0:
                session.score(index)
                anchor = index
                target = session.plan(index, robot.state())
                session.chunks[-1]["boundary_late_ms"] = round(late, 3)
                if session.ensemble is not None:
                    session.plans = [(s, p) for s, p in session.plans if index < s + len(p)] + [(index, target)]
            if streaming and index % STEPS:
                # Per-frame baseline: newest teacher frame, from the measured position.
                history, _ = session.inputs.window(index)
                position = robot.state()[0]
                command = session.policy.frame(history, session.limit_tensor, position)
                session.reference[index] = position
            else:
                command = target[index - anchor]
                if session.ensemble is not None and session.chunks[-1]["fallback"] != "cold_start":
                    live_plans = [(index - s, p[index - s]) for s, p in session.plans if s <= index < s + len(p)]
                    w = np.array([np.exp(-session.ensemble * age) for age, _ in live_plans])
                    command = (w[:, None] * np.stack([c for _, c in live_plans])).sum(0) / w.sum()
                session.reference[index] = (np.asarray(session.chunks[-1]["initial_state_q"])[0]
                                            if index == anchor else session.commanded[index - 1])
                if session.direct_policy is not None:
                    history, _ = session.inputs.window(index)
                    position = robot.state()[0]
                    live = session.direct_policy.frame(history, session.limit_tensor, position)
                    command = command.copy()
                    command[session.direct] = live[session.direct]
                    session.reference[index, session.direct] = position[session.direct]
            session.commanded[index] = command
            robot.command(command)
            robot.advance(FRAME_S)
            if pacer is not None:
                pacer.wait(boundary + FRAME_S)
            session.measured[index] = robot.state()[0]
            if on_frame is not None:
                on_frame(index, session)
        index = session.frames
    except RobotFeedbackLost as error:
        if hasattr(robot, "hold"):
            robot.hold()
        session.truncate(index, str(error))
    if feed is not None:
        feed.deliver(session.frames * FRAME_S)
    session.score()


def motion_metrics(session: Session) -> dict:
    """Joint-limit compliance, tracking, smoothness and chunk timing for a session."""
    enabled, low, high, speed = session.limits.T
    commanded, measured = session.commanded, session.measured
    # Each chunk is planned from the measured position at its boundary (q_t), so the
    # speed check anchors every chunk there rather than at the previous command.
    # Each command is limited relative to its reference: the measured position where the
    # policy re-planned (every chunk start for G, every frame for the streaming baseline),
    # otherwise the previous command. Clipped into range as constrain_motion does.
    step = commanded - np.clip(session.reference, low, high)
    tol = 1e-5
    velocity = np.diff(measured, axis=0) / FRAME_S
    accel = np.diff(velocity, axis=0)
    starts = [round(c["start_s"] / FRAME_S) for c in session.chunks[1:]]
    boundary = [i - 1 for i in starts if 1 <= i - 1 < len(accel)]
    inside = np.setdiff1d(np.arange(len(accel)), boundary)
    timings = np.array([c["inference_ms"] for c in session.chunks])
    return {
        "commanded_within_position_limits": bool(((commanded >= low - tol) & (commanded <= high + tol)).all()),
        "commanded_within_speed_limits": bool((np.abs(step) <= speed * FRAME_S + tol).all()),
        "disabled_channels_max_abs_measured": float(np.abs(measured[:, enabled == 0]).max(initial=0)),
        "measured_outside_limits_frames": int(((measured < low - 0.01) | (measured > high + 0.01)).any(1).sum()),
        "mean_abs_tracking_error": dict(zip(CHANNELS, np.abs(commanded - measured).mean(0).round(5).tolist())),
        "mean_sq_accel_inside_chunks": float((accel[inside] ** 2).mean()) if len(inside) else None,
        "mean_sq_accel_at_boundaries": float((accel[boundary] ** 2).mean()) if boundary else None,
        "inference_ms": {"mean": float(timings.mean()), "max": float(timings.max())},
        "boundary_late_ms": ({"mean": float(np.mean(late)), "max": float(np.max(late))}
                             if (late := [c["boundary_late_ms"] for c in session.chunks if "boundary_late_ms" in c])
                             else None),
        "fallback_chunks": {kind: sum(c["fallback"] == kind for c in session.chunks)
                            for kind in ("cold_start", "no_teacher_motion")},
    }


def write_session(session: Session, output: Path, meta: dict) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    metrics = motion_metrics(session)
    chunks = [{k: v for k, v in c.items() if k != "context"} for c in session.chunks]
    meta = {**meta, "capabilities": dict(zip(CHANNELS, session.limits.tolist())), "aborted": session.aborted}
    np.savez_compressed(output / "realized-motion.npz", time_s=np.round(np.arange(1, session.frames + 1) * FRAME_S, 6),
                        channels=np.array(CHANNELS), robot_q=session.measured, commanded_q=session.commanded,
                        initial_state_q=np.array([c["initial_state_q"] for c in session.chunks], dtype=np.float32),
                        chunk_start_s=np.array([c["start_s"] for c in session.chunks]),
                        inference_ms=np.array([c["inference_ms"] for c in session.chunks]),
                        session=np.array(json.dumps(meta)))
    report = {**meta, "metrics": metrics, "chunks": chunks}
    (output / "interpretations.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def make_policy(generator: Path | None, observer: Path | None, policy: str):
    if policy == "projected":
        judge = None
        if observer is not None:
            # R can still score the baseline's realized motion.
            judge = torch.load(observer, map_location="cpu", weights_only=True)
            from .gr_model import Observer
            model = Observer(judge["context_dim"], len(judge["labels"]))
            model.load_state_dict(judge["weights"])
            return ProjectedPolicy(), model.eval(), judge["labels"], judge["context_dim"]
        return ProjectedPolicy(), None, None, None
    if generator is None:
        raise ValueError("--g is required for the G policy")
    chosen = GPolicy(generator, observer)
    return chosen, chosen.r, chosen.metadata["labels"], chosen.context_dim


def replay(stream: Path, generator: Path | None, observer: Path | None, profile: str, output: Path,
           calibration: Path | None = None, policy: str = "g", video: Path | None = None,
           audio: Path | None = None, title: str | None = None, robot: str = "mujoco",
           session_id: str | None = None, group: str | None = None, robot_address: str | None = None,
           replan: int = STEPS, direct: tuple[str, ...] = (), ensemble: float | None = None) -> dict:
    """Drive a robot adapter from a prepared stream.

    With MuJoCo or the kinematic adapter this is an offline integration check. With
    ``robot="network"`` the same inputs play on a bridged robot at wall-clock rate,
    which is how paired full/restricted trials share one conversation context.
    """
    torch.set_num_threads(1)
    limits = capability(profile, json.loads(calibration.read_text()) if calibration else None)
    chosen, judge, labels, context_dim = make_policy(generator, observer, policy)
    inputs = StreamInputs(stream)
    if context_dim is not None and inputs.context.shape[1] != context_dim:
        raise ValueError(f"Stream context width {inputs.context.shape[1]} differs from training ({context_dim})")
    session = Session(chosen, inputs, len(inputs.time_s), limits, judge, labels, replan=replan, direct=direct,
                      ensemble=ensemble)
    with np.load(stream, allow_pickle=False) as data:
        source = str(data["teacher_source"]) if "teacher_source" in data else "unrecorded"
    rating_video = output / "rating-source.mp4" if video else None
    meta = {"session_id": session_id or output.name, "participant_group": group, "origin": "simulator_replay",
            "teacher_source": source, "rating_video": str(rating_video) if rating_video else None,
            "context_id": stream.stem, "profile": profile if calibration is None else "custom",
            "policy": chosen.name, "g_sha256": chosen.digest, "stream": str(stream), "robot": robot,
            "synthetic_or_replay": True, "video": str(video) if video else None,
            "replan_ms": round(replan * FRAME_S * 1000), "direct_channels": list(direct), "ensemble_decay": ensemble}
    embodiment = run_robot(session, robot, limits, output, video, audio, title or f"{chosen.name} / {profile}",
                           rating_video=rating_video, robot_address=robot_address)
    if embodiment == "physical":
        meta.update(origin="physical_robot_replay", synthetic_or_replay=False,
                    rating_video=None, note="attach the camera recording with gr-trial --rating-video")
    elif robot == "network":
        meta["origin"] = "live_network_unknown_embodiment" if embodiment != "simulated" else "simulator_replay"
    report = write_session(session, output, meta)
    return report


def live(partner: Path, agent: Path | None, stereo: bool, teacher: Path, teacher_map: Path | None,
         embeddings: Path | None, generator: Path | None, observer: Path | None, profile: str,
         output: Path, calibration: Path | None = None, policy: str = "g", session_id: str | None = None,
         group: str | None = None, context_id: str | None = None, audio_latency_s: float = 0.0,
         teacher_offset_s: float = 0.0, states_offset_s: float = 0.0, robot: str = "mujoco",
         video: Path | None = None, title: str | None = None) -> dict:
    """Live-path rehearsal: sources arrive over time and G only sees what has arrived.

    Sources are recorded files carrying ``arrival_s``; a real deployment pushes the
    same samples into ``LiveInputs`` from the DyaPlex, PersonaPlex and microphone
    processes and swaps the MuJoCo adapter for the robot's ``RobotInterface``.
    """
    from .audio import extract, load_tracks
    from .gr_data import load_states, load_teacher, teacher_source

    torch.set_num_threads(1)
    limits = capability(profile, json.loads(calibration.read_text()) if calibration else None)
    chosen, judge, labels, context_dim = make_policy(generator, observer, policy)
    features = extract(*load_tracks(partner, agent, stereo))
    frames = len(features.time_s)
    states = load_states(embeddings, states_offset_s) if embeddings else None
    inputs = LiveInputs(frames, states.values.shape[1] if states is not None else None)
    width = inputs.seen_context.shape[1]
    if context_dim is not None and width != context_dim:
        raise ValueError(f"Live context width {width} differs from training ({context_dim})")
    sources = {"teacher": load_teacher(teacher, teacher_map, teacher_offset_s),
               "audio": TimedSource(features.time_s, features.time_s + audio_latency_s, features.values,
                                    np.ones(frames, dtype=bool))}
    if states is not None:
        sources["states"] = states
    session = Session(chosen, inputs, frames, limits, judge, labels)
    rating_video = output / "rating-source.mp4" if video else None
    track = conversation_audio(partner, agent, output) if video else None
    run_robot(session, robot, limits, output, video, track, title or f"live {chosen.name} / {profile}",
              FileFeed(inputs, sources), rating_video=rating_video)
    output.mkdir(parents=True, exist_ok=True)
    inputs.save_stream(output / "stream.npz")
    meta = {"session_id": session_id or output.name, "participant_group": group,
            "context_id": context_id or partner.stem, "origin": "live_rehearsal_from_files",
            "teacher_source": teacher_source(teacher), "rating_video": str(rating_video) if rating_video else None,
            "profile": profile if calibration is None else "custom", "policy": chosen.name,
            "g_sha256": chosen.digest, "robot": robot, "audio_latency_s": audio_latency_s,
            "teacher": str(teacher), "personaplex": str(embeddings) if embeddings else None,
            "synthetic_or_replay": True, "video": str(video) if video else None}
    return write_session(session, output, meta)


def conversation_audio(partner: Path, agent: Path | None, output: Path) -> Path:
    """Both sides of the conversation in one track, so rating clips carry the context."""
    if agent is None:
        return partner
    import subprocess

    output.mkdir(parents=True, exist_ok=True)
    mixed = output / "conversation.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(partner), "-i", str(agent),
                    "-filter_complex", "amix=inputs=2:normalize=0", str(mixed)], check=True)
    return mixed


def run_robot(session: Session, robot: str, limits: np.ndarray, output: Path, video, audio, title, feed=None,
              rating_video: Path | None = None, robot_address: str | None = None) -> str:
    """Run the session on the chosen adapter and return the embodiment it reported."""
    if robot in ("kinematic", "network") and video is not None:
        raise ValueError("Video requires the MuJoCo adapter; film a physical robot with a camera")
    if robot == "kinematic":
        run_session(session, KinematicRobot(limits), feed)
        return "simulated"
    if robot == "network":
        from .gr_link import NetworkRobot, Pacer, SessionClock, parse_address

        if robot_address is None:
            raise ValueError("--robot network needs --robot-address HOST:PORT")
        adapter = NetworkRobot(parse_address(robot_address))
        try:
            run_session(session, adapter, feed, pacer=Pacer(SessionClock()))
        finally:
            adapter.close()
        return adapter.embodiment
    from .simulate import MujocoRobot

    adapter = MujocoRobot(limits, video=video, audio=audio, title=title, output=output, rating_video=rating_video)
    try:
        run_session(session, adapter, feed, on_frame=adapter.annotate)
    finally:
        report = adapter.close()
    output.mkdir(parents=True, exist_ok=True)
    (output / "simulation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["finite_state"] or report["self_contact_steps"]:
        raise RuntimeError(f"Simulation unstable or self-contact: {report}")
    return "simulated"
