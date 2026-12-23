"""HeadEnv tests: model, ranges, semantic signs, L/R mirroring, loop closure, stability, determinism."""
import math

import mujoco
import numpy as np
import pytest

from vera_sim.head_env import (CHANNEL_NAMES, CHANNELS, DEFAULT_MODEL, GEOM_GROUP_UNPLACED, MIRROR_PAIRS,
                               PROBES, HeadEnv)

EXPECTED_ORDER = ["neck_yaw", "neck_pitch", "neck_roll", "eye_yaw_L", "eye_yaw_R", "eye_pitch_L",
                  "eye_pitch_R", "blink_L", "blink_R", "brow_L", "brow_R", "jaw", "lip_upper", "lip_lower",
                  "corner_L", "corner_R"]
BIPOLAR = {"neck_yaw", "neck_pitch", "neck_roll", "eye_yaw_L", "eye_yaw_R", "eye_pitch_L", "eye_pitch_R",
           "brow_L", "brow_R"}
TOL_DEG, TOL_MM = 0.5, 0.1
PIN_TOL_MM = 0.05
MIRROR = np.diag([-1.0, 1.0, 1.0])


def idx(c):
    return CHANNEL_NAMES.index(c)


def info(env, c):
    return env.channel_info[idx(c)]


def hold(env, action, seconds):
    for _ in range(int(round(seconds / env.control_dt))):
        pos = env.step(action)
    return pos


def joint_err(env, c, target):
    """|reached - target| in deg or mm for channel c's output joint."""
    ci = info(env, c)
    q = env.data.qpos[env._qadr[idx(c)]]
    return abs(q - target) * (1000.0 if ci["linear"] else 180.0 / math.pi)


def pin_sites(m):
    out = []
    for i in range(m.nsite):
        n = m.site(i).name
        if n.endswith(" @parent"):
            out.append((n[:-len(" @parent")], i,
                        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n[:-len(" @parent")] + " @child")))
    return out


# ------------------------------------------------------------------ model
def test_model_compiles():
    m = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL))
    assert m.nbody == 38                      # world + 37 rigid groups
    assert m.njnt == 36                       # 16 outputs + 16 facial passives + 4 neck passives
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert np.isfinite(d.qacc).all()


def test_16_actuators(env):
    m = env.model
    assert m.nu == 16
    assert list(env.channel_names) == EXPECTED_ORDER
    for (c, jn, kind), ci in zip(CHANNELS, env.channel_info):
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
        assert a >= 0 and m.actuator(a).name == jn
        assert kind == ("bipolar" if c in BIPOLAR else "unipolar")
        # every actuator drives its channel's output joint, ctrlrange = joint range
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        assert m.actuator_trnid[a, 0] == j
        np.testing.assert_allclose(m.actuator_ctrlrange[a], m.jnt_range[j])


def test_pupil_markers_and_unplaced_group(env):
    m = env.model
    names = [m.geom(g).name for g in range(m.ngeom)]
    for s in "LR":
        g = names.index(f"Gaze pitch {s} pupil marker")
        assert m.geom_group[g] == 1 and m.body(m.geom_bodyid[g]).name == f"Gaze pitch {s}"
    unplaced = [g for g in range(m.ngeom) if m.geom_group[g] == GEOM_GROUP_UNPLACED]
    assert sorted(m.body(m.geom_bodyid[g]).name for g in unplaced) == sorted(
        ["Neck base", "Yaw table", "Yaw motor crank", "Yaw pushrod", "Pitch carrier", "Pitch motor crank",
         "Pitch pushrod"])
    assert all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 for g in unplaced)


# ------------------------------------------------------------------ mapping
def test_mapping_piecewise_about_neutral(env):
    for ci in env.channel_info:
        c = np.zeros(16)
        assert env.to_joint(c)[idx(ci["channel"])] == 0.0      # 0 = neutral / rest = joint 0
        for v in ([-1.0, -0.3, 0.4, 1.0] if ci["kind"] == "bipolar" else [0.25, 1.0]):
            c[idx(ci["channel"])] = v
            assert env.from_joint(env.to_joint(c))[idx(ci["channel"])] == pytest.approx(v, abs=1e-12)
    # neck pitch: asymmetric range, +1 = up = the joint's -16 deg limit (Pitch hinge +theta tips the face down)
    c = np.zeros(16)
    c[idx("neck_pitch")] = 1.0
    assert math.degrees(env.to_joint(c)[idx("neck_pitch")]) == pytest.approx(-16.0, abs=1e-3)   # XML stores 6 significant digits
    c[idx("neck_pitch")] = -1.0
    assert math.degrees(env.to_joint(c)[idx("neck_pitch")]) == pytest.approx(20.0, abs=1e-3)
    # out-of-range commands are clipped
    c[:] = 5.0
    np.testing.assert_allclose(env.from_joint(env.to_joint(c)), np.ones(16))


# ------------------------------------------------------------------ ranges
@pytest.mark.parametrize("c", EXPECTED_ORDER)
def test_joint_reaches_range(env, c):
    env.reset()
    ci = info(env, c)
    tol = TOL_MM if ci["linear"] else TOL_DEG
    ends = [(1.0, ci["at_plus1"]), (-1.0, ci["at_minus1"]), (0.0, 0.0)] if ci["kind"] == "bipolar" \
        else [(1.0, ci["at_1"]), (0.0, 0.0)]
    for cmd, target in ends:
        pos = hold(env, {c: cmd}, 0.5)
        assert joint_err(env, c, target) <= tol, f"{c} at {cmd:+}: off by {joint_err(env, c, target):.3f}"
        assert pos[idx(c)] == pytest.approx(cmd, abs=0.02)
    # together the two ends span the whole joint range
    assert {ci["lo"], ci["hi"]} == ({ci["at_minus1"], ci["at_plus1"]} if ci["kind"] == "bipolar"
                                    else {0.0, ci["at_1"]})


# ------------------------------------------------------------------ semantic signs
EXPECTED_SIGNS = {c: 1.0 for c in EXPECTED_ORDER}
EXPECTED_SIGNS.update(neck_pitch=-1.0, eye_pitch_L=-1.0, eye_pitch_R=-1.0)   # +theta about +x tips down


def test_signs_from_geometry(env):
    """The kinematic probe check at construction found each sign with a clear margin; the result
    is locked here so a CAD/model change that flips one is noticed."""
    for c in EXPECTED_ORDER:
        sc = env.sign_check[c]
        assert abs(sc["cosine"]) >= 0.5, (c, sc)
        assert env.signs[c] == sc["sign"]
    assert env.signs == EXPECTED_SIGNS


@pytest.mark.parametrize("c", EXPECTED_ORDER)
def test_semantic_sign_dynamic(env, c):
    """End to end through step(): a positive command moves the probe point along the semantic
    + direction in world coordinates (and a negative bipolar command the other way)."""
    probe, direction, meaning = PROBES[c]
    for cmd in ((0.5, -0.5) if c in BIPOLAR else (0.5,)):
        env.reset()
        p0 = env.probe_points()[probe]
        hold(env, {c: cmd}, 0.4)
        disp = env.probe_points()[probe] - p0
        n = np.linalg.norm(disp)
        assert n > 1e-5, f"{c}: probe {probe} did not move"
        cos = float(disp @ direction) / n
        assert np.sign(cos) == np.sign(cmd) and abs(cos) >= 0.5, \
            f"{c} {cmd:+}: expected '{meaning}', got displacement {disp * 1000} mm (cos {cos:+.2f})"


@pytest.mark.parametrize("s", "LR")
def test_blink_closed_covers_pupil(env, s):
    """blink 1 = closed: a ray straight at the pupil hits the lid; blink 0: it hits the pupil."""
    m, d = env.model, env.data
    gg = np.zeros(6, np.uint8)
    gg[1] = 1
    for cmd, hit_body in ((0.0, f"Gaze pitch {s}"), (1.0, f"Blink {s}")):
        env.reset()
        hold(env, {f"blink_{s}": cmd}, 0.4)
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"Gaze pitch {s} pupil marker")
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pc = (d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T).mean(0)
        eye = d.xpos[m.geom_bodyid[g]]
        fwd = (pc - eye) / np.linalg.norm(pc - eye)
        gid = np.array([-1], np.int32)
        dist = mujoco.mj_ray(m, d, pc + 0.05 * fwd, -fwd, gg, 1, -1, gid)
        assert dist > 0 and m.body(m.geom_bodyid[gid[0]]).name == hit_body, (cmd, m.geom(gid[0]).name)


# ------------------------------------------------------------------ mirroring
@pytest.mark.parametrize("pair", MIRROR_PAIRS, ids=[p[0][:-2] for p in MIRROR_PAIRS])
def test_mirrored_commands_mirror_world_motion(env, pair):
    """L command c and R command f*c (f = -1 for yaw, else +1) move mirrored points (x -> -x)
    on the two output bodies mirror-symmetrically, all along the trajectory. Probe points are
    mirrored by construction (not taken from the meshes; the iris parts are not mirror images,
    NOTES.md Ask Xingrui #11)."""
    L, R, f = pair
    m, d = env.model, env.data
    bl, br = (m.jnt_bodyid[env._jid[idx(c)]] for c in (L, R))
    for cmd in ((0.8, -0.8) if L in BIPOLAR else (0.8,)):
        env.reset()
        pl = d.xpos[bl] + np.array([0.01, -0.03, 0.01])
        loc = {b: d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b]) for b, p in ((bl, pl), (br, MIRROR @ pl))}
        w = lambda b: d.xpos[b] + d.xmat[b].reshape(3, 3) @ loc[b]  # noqa: E731
        a0l, a0r = w(bl), w(br)
        worst, mag = 0.0, 0.0
        for _ in range(int(0.6 / env.control_dt)):
            env.step({L: cmd, R: f * cmd})
            dl, dr = w(bl) - a0l, w(br) - a0r
            worst = max(worst, np.linalg.norm(dr - MIRROR @ dl))
            mag = max(mag, np.linalg.norm(dl))
        assert mag > 5e-4
        # 1 %: the tuned gains are rounded per side (e.g. Corner L kp 7430 vs R 7420 N/m)
        assert worst <= 0.01 * mag + 5e-6, f"{L}/{R} {cmd:+}: mirror error {worst * 1000:.4f} mm of {mag * 1000:.3f}"


# ------------------------------------------------------------------ loop closure
def _random_actions(kind, seed, T, lo):
    """per-ms command (env with control_dt = 1 ms), all 16 channels, full range.
    jumps:  a new independent uniform-random command every 20 ms (held, no blending)
    smooth: a new random pose every 0.1 s, cosine blend"""
    rng = np.random.default_rng(seed)
    if kind == "jumps":
        keys = lo + (1 - lo) * rng.random((int(T / 0.02) + 1, 16))
        return lambda k: keys[k // 20]
    seg = 0.1
    keys = lo + (1 - lo) * rng.random((int(T / seg) + 2, 16))

    def act(k):
        s = k * 0.001 / seg
        i = int(s)
        u = 0.5 * (1 - math.cos(math.pi * (s - i)))
        return keys[i] + (keys[i + 1] - keys[i]) * u
    return act


@pytest.mark.parametrize("kind,seed", [("jumps", 1), ("jumps", 4), ("smooth", 1)])
def test_pin_agreement_random_trajectory(kind, seed):
    """Loop-closing pin centres from their two bodies agree within 0.05 mm at every physics
    step, with the default slew-rate limit on. 'jumps': uniform-random full-range commands every
    20 ms for 6 s (worst case; without the slew limit this reaches ~0.09 mm, NOTES.md).
    'smooth': random poses every 0.1 s, cosine-blended."""
    e = HeadEnv(control_dt=0.001)            # one physics step per env step; slew limit at its default
    assert all(t is not None for t in e.slew_time.values())
    m, d = e.model, e.data
    pins = pin_sites(m)
    assert len(pins) == 10
    a = np.array([p for _, p, _ in pins])
    b = np.array([c for _, _, c in pins])
    act = _random_actions(kind, seed, 6.0, e._lo_c)
    worst = np.zeros(len(pins))
    for k in range(6000):
        e.step(act(k))
        worst = np.maximum(worst, np.linalg.norm(d.site_xpos[a] - d.site_xpos[b], axis=1) * 1000.0)
    e.close()
    bad = {n: round(float(w), 4) for (n, _, _), w in zip(pins, worst) if w >= PIN_TOL_MM}
    assert not bad, f"pins over {PIN_TOL_MM} mm: {bad}"


def test_slew_rate_limit():
    """servo targets move at most full range per slew_time (default 0.1 s); None turns it off;
    per-channel override by dict."""
    e = HeadEnv(control_dt=0.001)
    j = idx("jaw")
    rng = info(e, "jaw")["hi"] - info(e, "jaw")["lo"]
    prev = e.data.ctrl[e._aid[j]]
    for k in range(120):
        e.step({"jaw": 1.0})
        cur = e.data.ctrl[e._aid[j]]
        assert cur - prev <= rng * 0.001 / 0.1 + 1e-15
        prev = cur
        if k == 98:
            assert e.servo_targets()[j] < 1.0          # not there before 100 ms
    assert e.servo_targets()[j] == 1.0                   # lands exactly on the goal
    e.close()
    off = HeadEnv(control_dt=0.001, slew_time=None)
    off.step({"jaw": 1.0})
    assert off.servo_targets()[j] == 1.0                 # no limit: target jumps at once
    off.close()
    mixed = HeadEnv(control_dt=0.001, slew_time={"jaw": 0.5})
    assert mixed.slew_time["jaw"] == 0.5 and mixed.slew_time["neck_yaw"] == 0.1
    mixed.close()


# ------------------------------------------------------------------ stability, determinism
def test_10s_random_actions_no_nans(env):
    """10 s of independent uniform random commands at 50 Hz (full-range jumps every 20 ms)."""
    env.reset()
    rng = np.random.default_rng(2)
    lo = env._lo_c
    for _ in range(int(10.0 / env.control_dt)):
        pos = env.step(lo + (1 - lo) * rng.random(16))
        assert np.isfinite(pos).all()
    d = env.data
    assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and np.isfinite(d.qacc).all()
    assert env.time == pytest.approx(10.0)


def test_same_input_same_output():
    rng = np.random.default_rng(3)
    lo = np.array([-1.0 if c in BIPOLAR else 0.0 for c in EXPECTED_ORDER])
    acts = lo + (1 - lo) * rng.random((150, 16))
    runs = []
    for _ in range(2):
        e = HeadEnv(control_dt=1 / 30)
        runs.append((np.array([e.step(a) for a in acts]), e.data.qpos.copy(), e.data.qvel.copy()))
        # reset() on the same env reproduces the run too
        e.reset()
        again = np.array([e.step(a) for a in acts])
        assert np.array_equal(again, runs[-1][0])
        e.close()
    assert np.array_equal(runs[0][0], runs[1][0])
    assert np.array_equal(runs[0][1], runs[1][1]) and np.array_equal(runs[0][2], runs[1][2])


def test_dict_and_vector_actions_agree():
    e1, e2 = HeadEnv(), HeadEnv()
    v = np.zeros(16)
    v[idx("jaw")], v[idx("eye_yaw_L")] = 0.7, -0.4
    for _ in range(10):
        p1 = e1.step(v)
        p2 = e2.step({"jaw": 0.7, "eye_yaw_L": -0.4})
    assert np.array_equal(p1, p2)
    with pytest.raises(KeyError):
        e1.step({"mouth": 1.0})
    with pytest.raises(ValueError):
        e1.step(np.zeros(15))
    e1.close()
    e2.close()


def test_render(env):
    env.reset()
    img = env.render("front", 320, 240)
    assert img.shape == (240, 320, 3) and img.dtype == np.uint8 and img.max() > 0
    shown = env.render("front", 320, 240, show_unplaced_neck=True)
    assert not np.array_equal(img, shown)               # the neck meshes are hidden by default
    for cam in ("three_quarter", "side", "eyes", "mouth"):
        assert env.render(cam, 160, 120).shape == (120, 160, 3)
    with pytest.raises(KeyError):
        env.render("nope")
