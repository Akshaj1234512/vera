"""Check jaw experiments at every 2 ms physics step, including force clipping."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .flame import Flame
from .lip_bottleneck import OUTPUT, aperture_scores, feed_forward, physics_scores, tune_jaw
from .lip_geometry import LipRim, SIDE_STATIONS
from .physical import PhysicalAdaptor
from ..simulator.demo import robot_contacts
from ..simulator.motion import Motion, load_head
from ..simulator.playback import start


def substeps(head, pose, *, hold=False, rim=None, expected=None):
    jaw = head.act_id["jaw"]
    m, d = head.model, head.data
    qpos = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    low, high = m.jnt_range[m.actuator_trnid[:, 0]].T
    force_limit = float(head.model.actuator_forcerange[jaw, 1])
    max_force = max_excursion = 0.
    force_steps = contact_steps = ticks = 0
    samples, points, forces = [], [], []
    start(head, pose)
    for frame in range(len(pose.targets)):
        seconds = frame / pose.fps
        while d.time + m.opt.timestep / 2 < seconds:
            if not hold:
                d.ctrl[:] = pose.sample(d.time)
            mujoco.mj_step(m, d)
            force = abs(float(d.actuator_force[jaw]))
            max_force = max(max_force, force)
            force_steps += force >= force_limit-1e-9
            q = d.qpos[qpos]
            max_excursion = max(max_excursion, float(max(low[jaw]-q[jaw], q[jaw]-high[jaw])))
            if d.ncon:
                contact_steps += bool(robot_contacts(m, d))
            ticks += 1
        mujoco.mj_forward(m, d)
        if expected is not None or rim is not None:
            samples.append(d.qpos[qpos].copy())
        if rim is not None:
            points.append(rim.separation(d)*1000)
            forces.append(d.actuator_force[jaw])
        if hold:
            d.ctrl[:] = pose.targets[frame]
    report = dict(ticks=ticks, peak_force_Nm=max_force, force_limit_steps=force_steps,
                  contact_steps=contact_steps, largest_jaw_overrun_rad=max_excursion,
                  warnings={mujoco.mjtWarning(i).name: w.number for i, w in enumerate(d.warning) if w.number})
    assert report["peak_force_Nm"] <= force_limit + 1e-10
    if samples:
        assert np.isfinite(samples).all()
    if expected is not None:
        np.testing.assert_array_equal(samples, expected)
    return report, np.array(samples), np.array(points), np.array(forces)


def verify(out):
    report = json.loads((out/"metrics.json").read_text())
    stock, tuned = load_head(), load_head()
    tune_jaw(tuned)
    rims = LipRim(stock.model, SIDE_STATIONS)
    tau = report["causal_tau_s"]
    geometry_scale = report.get("flame_to_kian_scale")
    if geometry_scale is None:
        geometry_scale = PhysicalAdaptor(Flame(), stock, preserve_lip_contact=False).scale
    result = {"tracks": [], "synthetic_stress": {}}
    for row in report["tracks"]:
        path = out/(row["record"]+".npz")
        with np.load(path) as d:
            target, q1, ref, speech = (d[k] for k in ("flame", "q1", "ref", "speech"))
            trials = {
                "current": (stock, q1, False),
                "pd2": (tuned, q1, False),
                "zoh": (stock, q1, True),
                "pd2_zoh": (tuned, q1, True),
                "causal": (stock, feed_forward(stock, q1, tau), True),
            }
            tests = {}
            for name, (rig, controls, hold) in trials.items():
                expected = d[f"{name}_q"] if f"{name}_q" in d else None
                checks, q, points, forces = substeps(rig, Motion(controls, 25), hold=hold, rim=rims,
                                                    expected=expected)
                scores = aperture_scores(points, ref, speech, np.maximum(0, target)*geometry_scale)
                compare = dict(warnings=checks["warnings"], clock_error_ms=0., contact_frames=0,
                               q=q, force=forces)
                dynamics = physics_scores(compare, q1, rig)
                tests[name] = dict(**checks, aperture=scores, lag_ms=dynamics["delay_ms"],
                                   jaw_mae_rad=dynamics["jaw_mae_rad"])
            result["tracks"].append(dict(record=row["record"], split=row["split"], methods=tests))
    j = stock.act_id["jaw"]
    q = np.tile(stock.model.key_ctrl[0], (100, 1))
    q[:, j] = np.repeat([0., .35, -.02, .45, 0., .45, -.02, .35, 0., .45], 10)
    for name, rig in (("current", stock), ("pd2", tuned), ("zoh", stock), ("pd2_zoh", tuned), ("causal", stock)):
        controls = feed_forward(stock, q, tau) if name == "causal" else q
        result["synthetic_stress"][name] = substeps(rig, Motion(controls, 25),
                                                    hold=name in {"zoh", "pd2_zoh", "causal"})[0]
    (out/"substeps.json").write_text(json.dumps(result, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    verify(parser.parse_args().out)


if __name__ == "__main__":
    main()
