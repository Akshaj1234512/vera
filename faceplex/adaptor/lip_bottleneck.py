"""Isolated Phase 3 aperture, pose and servo experiments on frozen trajectories."""

import argparse
import json
from pathlib import Path
import warnings

import mujoco
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.spatial.transform import Rotation

from .flame import Flame
from .lip_geometry import CENTRAL, LIP_SLIDES, LipRim, SIDE_STATIONS
from .physical import LIP, PhysicalAdaptor
from .pose_preview import UNILS_TO_KIAN
from .rig_geometry import RigSurface
from .verify_lip_closure import DATA, FPS, GAP, closed
from .verify_pilot import best_delay
from ..simulator.demo import robot_contacts
from ..simulator.motion import Motion, load_head
from ..simulator.playback import advance, start


PREVIOUS = DATA / "phase3/lip-closure"
OUTPUT = DATA / "phase3/lip-bottleneck"
JAW_GAIN_FACTOR = 2.
STEP = np.r_[.01, np.full(6, .001)]


def trajectory_bounds(head, q):
    low, high = head.model.actuator_ctrlrange.T
    return np.isclose(q, low, atol=1e-9, rtol=0) | np.isclose(q, high, atol=1e-9, rtol=0)


class Geometry:
    def __init__(self, head, landmarks):
        self.model = head.model
        self.data = mujoco.MjData(self.model)
        self.order = [head.jnt_qadr[n] for n in head.names]
        self.controls = [head.act_id[n] for n in ("jaw", *LIP_SLIDES)]
        self.rim = LipRim(self.model, SIDE_STATIONS)
        # The outer lips and chin all live on face_skin. Read the same weights
        # and body-local binds as LipRim, only for these outer landmarks.
        self.ids = landmarks
        self.weights = np.zeros((len(self.rim.bodies), len(landmarks)))
        first = self.model.skin_boneadr[self.model.skin("face_skin").id]
        bones = np.arange(first, first + len(self.rim.bodies))
        for i, b in enumerate(bones):
            start_idx = self.model.skin_bonevertadr[b]
            stop_idx = start_idx + self.model.skin_bonevertnum[b]
            ids = self.model.skin_bonevertid[start_idx:stop_idx]
            _, local, match = np.intersect1d(ids, landmarks, return_indices=True)
            self.weights[i, match] = self.model.skin_bonevertweight[start_idx + local]
        bind = Rotation.from_quat(self.model.skin_bonebindquat[bones][:, [1, 2, 3, 0]]).inv().as_matrix()
        self.local = np.einsum("bij,bpj->bpi", bind,
                               self.model.skin_vert[landmarks] - self.model.skin_bonebindpos[bones, None])
        np.testing.assert_allclose(self.weights.sum(0), 1, atol=1e-6, rtol=0)

    def position(self, q):
        self.data.qpos[self.order] = q
        mujoco.mj_kinematics(self.model, self.data)

    def points(self):
        data = self.data
        b = self.rim.bodies
        world = np.einsum("bij,bpj->bpi", data.xmat[b].reshape(-1, 3, 3), self.local) + data.xpos[b, None]
        points = np.einsum("bp,bpi->pi", self.weights, world)
        return (points - data.xpos[self.rim.skull]) @ data.xmat[self.rim.skull].reshape(3, 3)

    def evaluate(self, q):
        self.position(q)
        return self.rim.separation(self.data) * 1000, self.points() * 1000


def fit_pose(geometry, q, original, goal, blend):
    """Minimize the worst central gap while keeping clearance and outer shape."""
    ids = geometry.controls
    current_gap, outer = geometry.evaluate(q)
    central = current_gap[CENTRAL]
    if closed(central):
        return q, "already closed"
    low, high = geometry.model.actuator_ctrlrange[ids].T
    # No new saturated channels. Respect exactly the previous correction budget.
    off_limit = (q[ids] > low + 1e-8) & (q[ids] < high - 1e-8)
    lower = np.maximum(low + off_limit * 1e-8, original[ids] - np.r_[.04, np.full(6, .002)] * blend)
    upper = np.minimum(high - off_limit * 1e-8, original[ids] + np.r_[0., np.full(6, .002)] * blend)
    lower[0] = max(lower[0], min(original[ids[0]], 0))
    # The incumbent is feasible. These min/max also absorb roundoff at its bounds.
    bounds = list(zip(np.minimum((lower - q[ids]) / STEP, 0), np.maximum((upper - q[ids]) / STEP, 0)))
    dr, douter = [], []
    for index, step in zip(ids, STEP):
        sample = q.copy()
        sample[index] += step * .1
        rim, anchor = geometry.evaluate(sample)
        dr.append((rim - current_gap) * 10)
        douter.append((anchor - outer) * 10)
    dr, douter = np.array(dr), np.array(douter)
    z = current_gap[:, 2]
    depth = current_gap[CENTRAL, 0]
    upper_depth = np.maximum(2., np.abs(depth))
    # Per-station guard never deepens an existing projection overlap. A 0.04 mm
    # margin is reserved where there is clearance for the local linearization.
    safe_z = np.minimum(z, -.46)
    matrix = np.vstack((np.c_[dr[:, :, 2].T, np.zeros(len(z))],
                        np.c_[dr[:, CENTRAL, 0].T, np.zeros(3)],
                        np.c_[dr[:, CENTRAL, 2].T, -np.ones(3)]))
    linear = LinearConstraint(matrix, np.r_[safe_z - z, -upper_depth - depth, [-np.inf] * 3],
                              np.r_[[np.inf] * len(z), upper_depth - depth, -central[:, 2]])
    residual = outer - goal

    def landmark_budget(x):
        error = residual + np.einsum("k,kij->ij", x[:-1], douter)
        delta = np.square(residual).sum(axis=1) - np.square(error).sum(axis=1)
        return np.r_[delta[:-1].sum(), delta[-1]] + 1e-6

    def objective(x):
        return x[-1] + .001 * (x[:-1] @ x[:-1]), np.r_[.002 * x[:-1], 1.]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        answer = minimize(objective, np.r_[np.zeros(len(ids)), max(0., central[:, 2].max())],
                          jac=True, method="SLSQP", bounds=[*bounds, (0, None)],
                          constraints=[linear, {"type": "ineq", "fun": landmark_budget}],
                          options={"ftol": 1e-8, "maxiter": 65})
    if not answer.success:
        return q, "solver fallback" if not caught else "solver fallback with warning"
    result = q.copy()
    result[ids] += answer.x[:-1] * STEP
    result[ids] = np.clip(result[ids], low, high)
    rim, anchor = geometry.evaluate(result)
    # Verify the nonlinear FK result, not just the surrogate.
    err = np.linalg.norm(anchor - goal, axis=-1)
    incumbent = np.linalg.norm(outer - goal, axis=-1)
    if (rim[CENTRAL, 2].max() >= central[:, 2].max() - .001
            or np.any(rim[:, 2] < np.minimum(z, -GAP) - .005)
            or np.any(np.abs(rim[CENTRAL, 0]) > upper_depth + .005)
            or np.mean(err[:-1]**2) > np.mean(incumbent[:-1]**2) + 1e-5
            or err[-1] > incumbent[-1] + .0001):
        return q, "exact check fallback"
    return result, "accepted with warning" if caught else "accepted"


def tune_jaw(head):
    j = head.act_id["jaw"]
    m = head.model
    passive = m.dof_damping[head.jnt_qadr["jaw"]]
    kp = m.actuator_gainprm[j, 0]
    kv = -m.actuator_biasprm[j, 2]
    m.actuator_gainprm[j, 0] = kp * JAW_GAIN_FACTOR
    m.actuator_biasprm[j, 1] = -m.actuator_gainprm[j, 0]
    m.actuator_biasprm[j, 2] = -((kv + passive) * np.sqrt(JAW_GAIN_FACTOR) - passive)
    return dict(kp_before=kp, kv_before=kv, kp_after=m.actuator_gainprm[j, 0],
                kv_after=-m.actuator_biasprm[j, 2], passive=passive)


def feed_forward(head, targets, tau):
    """Clipped inverse first-order steering using current and previous samples."""
    jaw = head.act_id["jaw"]
    delta = np.diff(targets[:, jaw], prepend=targets[0, jaw])
    q = targets.copy()
    q[:, jaw] = np.clip(targets[:, jaw] + tau * FPS * delta, *head.ctrl_range("jaw"))
    return q


def replay(head, geometry, targets, *, hold=False):
    j = head.act_id["jaw"]
    model, data = head.model, head.data
    motion = Motion(targets, FPS)
    start(head, motion)
    positions, apertures, forces, times = [], [], [], []
    contacts = 0
    for i in range(len(targets)):
        t = i / FPS
        if hold:
            # At frame arrival, mechanics still reflect the preceding commands.
            # Controls released at this frame influence subsequent time steps.
            while data.time + model.opt.timestep / 2 < t:
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
        else:
            advance(model, data, motion, t)
        positions.append(data.qpos[geometry.order].copy())
        apertures.append(geometry.rim.separation(data) * 1000)
        forces.append(float(data.actuator_force[j]))
        times.append(data.time)
        contacts += bool(robot_contacts(model, data))
        if hold:
            data.ctrl[:] = targets[i]
    return dict(q=np.asarray(positions), rim=np.asarray(apertures), force=np.asarray(forces),
                contact_frames=contacts, clock_error_ms=1000*float(np.max(np.abs(np.arange(len(times))/FPS-times))),
                warnings={mujoco.mjtWarning(i).name: w.number for i, w in enumerate(data.warning) if w.number})


def step_probe(head):
    m, d = head.model, head.data
    j, qi = head.act_id["jaw"], head.jnt_qadr["jaw"]
    time = np.arange(1, 251) * m.opt.timestep
    rows = []
    for amplitude in (.1, .2, .35):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for target in (amplitude, 0.):
            previous = float(d.qpos[qi])
            d.ctrl[j] = target
            values, forces = [], []
            for _ in time:
                mujoco.mj_step(m, d)
                values.append(d.qpos[qi])
                forces.append(abs(d.actuator_force[j]))
            fraction = (np.array(values) - previous) / (target - previous)
            def crossing(level):
                locations = np.flatnonzero(fraction >= level)
                return round(1000 * time[locations[0]]) if len(locations) else None
            rows.append(dict(target=target, opening_amplitude=amplitude,
                             t50_ms=crossing(.50), t63_ms=crossing(.632), t90_ms=crossing(.90),
                             overshoot_rad=max(0., float(fraction.max()-1) * abs(target-previous)),
                             peak_force_Nm=max(forces)))
    return rows


def aperture_scores(rim, ref, speech, target):
    seam = rim[:, CENTRAL]
    count = closed(seam)
    return dict(closure=int((count & ref).sum()), speaking_closure=int((count & ref & speech).sum()),
                false_closure=int((count & ~ref & speech).sum()),
                wide_closure=int((closed(rim) & ref & speech).sum()),
                overlap=int((rim[:, :, 2].min(1) < -GAP).sum()),
                mae_mm=float(np.mean(np.abs(np.maximum(0, seam[:, :, 2])-target))),
                widest_at_speech_reference_mm=float(seam[ref & speech, :, 2].max(1).sum()))


def physics_scores(result, target, head):
    j = head.act_id["jaw"]
    q = result["q"]
    assert np.isfinite(q).all() and np.isfinite(result["force"]).all()
    qdiff = q[:, j] - target[:, j]
    low, high = head.model.actuator_ctrlrange[:, :].T
    force = np.abs(result["force"])
    return dict(**best_delay(target[:, j], q[:, j], 1/FPS, 6),
                jaw_mae_rad=float(np.mean(np.abs(qdiff))),
                jaw_overrun_rad=max(0., float(np.max(np.maximum(low[j]-q[:, j], q[:, j]-high[j])))),
                peak_force_Nm=float(force.max()), force_limit_frames=int((force >= 3.-1e-8).sum()),
                contact_frames=result["contact_frames"], warnings=result["warnings"],
                clock_error_ms=result["clock_error_ms"])


def jaw_counterfactuals(geometry, desired, actual, jaw, slides, reference):
    """Replay hybrid poses to attribute the widest signed aperture increment."""
    variants = []
    for columns in ([], [jaw], slides, [jaw, *slides]):
        hybrid = actual.copy()
        hybrid[:, columns] = desired[:, columns]
        variants.append(np.array([geometry.evaluate(q)[0][CENTRAL] for q in hybrid]))
    measured, restore_jaw, restore_slides, restore_both = variants
    widest = lambda rim: rim[:, :, 2].max(1)
    d, c, b, a = map(widest, variants)
    jaw_effect = .5 * ((b-a) + (d-c))
    slides_effect = .5 * ((c-a) + (d-b))
    return dict(restore_jaw=restore_jaw, restore_slides=restore_slides, restore_both=restore_both,
                jaw_effect_mm=jaw_effect, slide_effect_mm=slides_effect, remainder_mm=a-widest(reference))


def compare(out):
    out.mkdir(parents=True, exist_ok=True)
    stock, tuned = load_head(), load_head()
    flame = Flame()
    adaptor = PhysicalAdaptor(flame, stock, preserve_lip_contact=False)
    anchor_ids = adaptor.robot_ids[[*range(8), 24]]
    geometry = Geometry(stock, anchor_ids)
    full = RigSurface(stock)
    rng = np.random.default_rng(70)
    lo, hi = stock.model.actuator_ctrlrange.T
    max_renderer_error = 0.
    for q in rng.uniform(lo, hi, (16, len(lo))):
        geometry.position(q)
        full.data.qpos[geometry.order] = q
        surface = full.points()[0]
        anchors_error = np.abs(geometry.points()-surface[anchor_ids]).max()
        lip_error = np.abs(geometry.rim.points(geometry.data)-geometry.rim.interpolate(surface[geometry.rim.ids])).max()
        max_renderer_error = max(max_renderer_error, anchors_error, lip_error)
    assert max_renderer_error < 1.e-6
    tune = tune_jaw(tuned)
    step = dict(stock=step_probe(stock), pd2=step_probe(tuned))
    assert max(p["overshoot_rad"] for p in step["pd2"]) < .01
    assert max(p["peak_force_Nm"] for p in step["pd2"]) <= 3.
    assert np.median([p["t90_ms"] for p in step["pd2"]]) < np.median([p["t90_ms"] for p in step["stock"]])
    tau = float(np.median([p["t63_ms"] for p in step["stock"]]) / 1000)
    prior = json.loads((PREVIOUS / "metrics.json").read_text())
    stock_probes = np.load(PREVIOUS / "actuator-test.npz")["after"]
    variants = {"stock": (stock, stock_probes, False), "pd2": (tuned, stock_probes, False),
                "zoh": (stock, stock_probes, True), "causal": (stock, feed_forward(stock, stock_probes, tau), True)}
    pulses = {}
    for name, (rig, controls, hold) in variants.items():
        r = replay(rig, geometry, controls, hold=hold)
        hit = closed(r["rim"][:, CENTRAL])
        pulses[name] = dict(physics=physics_scores(r, stock_probes, rig),
                            hits=[int(hit[25+32*i:25+32*i+15].sum()) for i in range(5)])
    all_rows = []
    for item in prior["tracks"]:
        key = item["record"]
        raw_paths = [DATA / "phase2/raw/records", DATA / "phase3/verification/raw-integration/raw/records"]
        shape_path = next(root / f"{key}.npz" for root in raw_paths if (root / f"{key}.npz").is_file())
        with np.load(shape_path) as data:
            shape = data["shapecode"]
        neutral = flame.decode(np.zeros((1, 108)), shape, global_pose=False)
        start_rig = adaptor.neutral[[*range(8), 24]] * 1000
        neutral_anchor = flame.landmarks(neutral)[0, LIP]
        with np.load(PREVIOUS/f"{key}.npz") as frozen:
            q0, q1, lmk, source, audio, motion = (frozen[k] for k in ("before", "after", "lmk", "source", "audio", "motion"))
            prior_aperture = frozen["sep"]
        chin = flame.decode(motion, shape, global_pose=False)[:, adaptor.extra_flame_ids[-1]]
        delta = np.concatenate((lmk[:, LIP] - neutral_anchor, (chin-neutral[0, adaptor.extra_flame_ids[-1]])[:, None]), axis=1)
        target_outer = start_rig + (delta @ UNILS_TO_KIAN.T) * (adaptor.scale * 1000)
        # Read the originally published VAD mask on its original clock.
        prepared = list((DATA/"phase2/prepared"/item["split"]).glob("*.npz"))
        prepared += list((DATA/"phase3/verification/raw-integration/prepared"/item["split"]).glob("*.npz"))
        for path in prepared:
            with np.load(path) as pair:
                keys = pair["record_keys"].tolist()
                if key in keys:
                    speech = pair["speaking"][keys.index(key)]
                    break
        else:
            raise FileNotFoundError(f"No prepared speech mask for {key}")
        ref = source.max(1) <= GAP
        blend = np.clip((2.-source.max(1)) / (2.-GAP), 0, 1)
        blend = blend**2 * (3.-2.*blend)
        q2 = q1.copy()
        reasons = {}
        for i in np.flatnonzero(blend):
            q2[i], reason = fit_pose(geometry, q1[i], q0[i], target_outer[i], blend[i])
            reasons[reason] = reasons.get(reason, 0) + 1
        command = {name: np.array([geometry.evaluate(q)[0] for q in values])
                   for name, values in (("original", q0), ("current", q1), ("bounded", q2))}
        direct = []
        for q in q1:
            geometry.data.qpos[geometry.order] = q
            mujoco.mj_forward(geometry.model, geometry.data)
            direct.append(geometry.rim.separation(geometry.data)*1000)
        direct = np.array(direct)
        fk_error = float(np.max(np.abs(direct - command["current"])))
        assert fk_error < 1e-6
        conservative = feed_forward(stock, q1, tau)
        runs = {"original": replay(stock, geometry, q0), "current": replay(stock, geometry, q1),
                "bounded": replay(stock, geometry, q2), "pd2": replay(tuned, geometry, q1),
                "zoh": replay(stock, geometry, q1, hold=True), "causal": replay(stock, geometry, conservative, hold=True)}
        np.testing.assert_allclose(command["current"][:, CENTRAL], prior_aperture[1, 0], atol=1e-7, rtol=0)
        np.testing.assert_allclose(runs["current"]["rim"][:, CENTRAL], prior_aperture[1, 1], atol=1e-7, rtol=0)
        if not all_rows:
            truncated = feed_forward(stock, q1[:64], tau)
            np.testing.assert_array_equal(truncated, conservative[:64])
            prefix = replay(stock, geometry, truncated, hold=True)
            np.testing.assert_array_equal(prefix["q"], runs["causal"]["q"][:64])
        jaw, *slides = geometry.controls
        hybrids = jaw_counterfactuals(geometry, q1, runs["current"]["q"], jaw, slides, direct[:, CENTRAL])
        fx_error = (runs["current"]["rim"][:, CENTRAL, 2].max(1) - direct[:, CENTRAL, 2].max(1))
        np.testing.assert_allclose(fx_error, sum(hybrids[k] for k in ("jaw_effect_mm","slide_effect_mm","remainder_mm")),
                                   atol=5e-9, rtol=0)
        metrics = {}
        target = np.maximum(0, source) * adaptor.scale
        for name, replayed in runs.items():
            metrics[name] = dict(physics_scores(replayed, q0 if name=="original" else q2 if name=="bounded" else q1, stock),
                                 physical=aperture_scores(replayed["rim"], ref, speech, target))
            if name in command:
                qtarget = {"original": q0, "current": q1, "bounded": q2}[name]
                metrics[name]["direct"] = aperture_scores(command[name], ref, speech, target)
                err = np.array([geometry.evaluate(q)[1] for q in qtarget]) - target_outer
                metrics[name]["outer_landmark_squared_mm_sum"] = float(np.square(err[:, :-1]).sum())
                metrics[name]["chin_squared_mm_sum"] = float(np.square(err[:, -1]).sum())
                metrics[name]["lip_saturation"] = int(trajectory_bounds(stock, qtarget)[:, slides].any(1).sum())
        eps = 1e-9
        assert (q2 >= lo-eps).all() and (q2 <= hi+eps).all()
        assert np.max(np.abs(q2[:, slides]-q0[:, slides])) < .002000001
        assert not (trajectory_bounds(stock, q2)[:, slides] & ~trajectory_bounds(stock, q1)[:, slides]).any()
        for k in ("outer_landmark_squared_mm_sum","chin_squared_mm_sum"):
            assert metrics["bounded"][k] <= metrics["current"][k]+.01, k
        desired_closure = ref & speech
        kin_hit = closed(direct[:, CENTRAL])
        phys_hit = closed(runs["current"]["rim"][:, CENTRAL])
        transitions = {
            "both": int((desired_closure & kin_hit & phys_hit).sum()),
            "direct_only": int((desired_closure & kin_hit & ~phys_hit).sum()),
            "physics_only": int((desired_closure & ~kin_hit & phys_hit).sum()),
            "neither": int((desired_closure & ~kin_hit & ~phys_hit).sum()),
        }
        row = dict(record=key, split=item["split"], n=len(ref), speech_reference=int(desired_closure.sum()),
                   transitions=transitions, methods=metrics, optimized=reasons, max_fk_error_mm=fk_error)
        all_rows.append(row)
        np.savez_compressed(out/f"{key}.npz", audio=audio, flame=source, ref=ref, speech=speech, q0=q0, q1=q1, q2=q2,
                            **{f"{n}_q": r["q"] for n, r in runs.items()},
                            **{f"{n}_rim": r["rim"] for n, r in runs.items()},
                            **{f"{n}_direct": r for n, r in command.items()}, **hybrids)
        print(key, row["speech_reference"], transitions, reasons, flush=True)
    assert sum(r["speech_reference"] for r in all_rows) == 236
    assert sum(r["methods"]["current"]["physical"]["speaking_closure"] for r in all_rows) == 21
    assert sum(r["methods"]["current"]["direct"]["speaking_closure"] for r in all_rows) == 84
    report = dict(max_deformed_surface_error_um=max_renderer_error*1e6, actuator=tune, step_probe=step,
                  flame_to_kian_scale=adaptor.scale,
                  causal_tau_s=tau, pulse_frames_at_25hz=pulses, tracks=all_rows)
    (out/"metrics.json").write_text(json.dumps(report, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    compare(parser.parse_args().out)


if __name__ == "__main__":
    main()
