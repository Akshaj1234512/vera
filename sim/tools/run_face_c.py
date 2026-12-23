#!/usr/bin/env python3
"""Exercise the MJCF of the sim face from Xingrui's CAD: channel sweep video, neutral close-ups, compound pose, range table.

Usage:
  MUJOCO_GL=egl run_face_c.py --model sim/faces/face_c_serviceable.xml \
      --linked cad/hero-head/serviceable-head/review/linked-joints.json --outdir sim/out
Writes (overwriting) in --outdir:
  face_c_sweep.mp4   each actuator swept neutral->min->max->min->neutral in turn, 3/4 camera,
                     channel name + commanded/actual value overlaid. During the neck yaw and
                     pitch segments an inset shows that four-bar as a schematic drawn from the
                     simulated joint anchors and pin sites (ground grey, servo crank orange,
                     pushrod red, output rocker blue; both horn-pin sites marked), all meshes faded,
                     and the servo crank angle is overlaid. A schematic, because the CAD meshes of
                     the V5 neck parts are not at their joints (NOTES.md, Ask Xingrui).
  closeup_eyes.png, closeup_mouth.png   kinematic neutral pose (qpos = 0), front view
  compound_max.png   all 13 facial channels commanded to max (neck neutral), after settling
  face_c_ranges.json the range table printed to stdout, plus the loop-closure check
The sim runs with full dynamics (gravity, actuators); "reached" values are the joint
positions at the end of each hold.

Loop-closure check: the loop-closing pins of the facial linkages are not modelled
(their passive joints are slaved to the output by joint equalities instead). Each pin has a
site on both of its bodies ("<pin> @parent" / "<pin> @child"). At every physics step of the
sweep and of the compound settle, the distance between the two sites is recorded; the
worst per pin (overall, and at the end of holds) must be <= --pin-tol mm, else exit 1.

Renders show geom groups 1 (visual) and 2 (the unplaced V5 neck meshes, NOTES.md Ask #9),
so these videos look as before the split. The pupil markers are part of the model
(build_mjcf.py / pupil_markers.py).

Diagnostic mode (--diag): writes only face_c_sweep_diag.mp4 and face_c_motion.json.
Each channel gets its own
camera, its output body is drawn in a bright colour, and the face shell (Head chassis, plus
Jaw for the lip segments) is semi-transparent for the corner and lip segments. It prints,
per channel, every body whose world displacement over the sweep exceeds --move-tol mm,
and flags bodies outside the output body's subtree.
"""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import repo_paths as P  # noqa: E402  (sibling tool: default paths)

VIS_GROUPS = (1, 2)    # visual meshes + unplaced V5 neck meshes
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NECK = {"Yaw table pivot", "Pitch hinge", "Neck roll servo"}
# neck four-bar inset: joints (output pivot, servo, output pin) + horn pin, camera az/el
# (yaw loop is in a z plane: view from above; pitch loop in an x plane: view from +x)
NECK_FOURBAR = {
    "Yaw table pivot": dict(servo="Yaw servo", out_pin="Yaw output pin", horn="Yaw horn pin",
                            az=-90.0, el=-89.0, fade=0.04),   # seen through the yaw table: fade more
    "Pitch hinge": dict(servo="Pitch servo", out_pin="Pitch output pin", horn="Pitch horn pin",
                        az=180.0, el=0.0, fade=0.15),
}
LINK_RGBA = {"ground": (0.55, 0.55, 0.55, 1), "crank": (1.0, 0.45, 0.0, 1),
             "pushrod": (0.85, 0.1, 0.1, 1), "rocker": (0.1, 0.35, 0.9, 1)}
RANGE_NOTE = {"Yaw table pivot": "   (PLACEHOLDER range)",
              "Pitch hinge": "   (PLACEHOLDER range, clamped by the four-bar)"}
INSET_FRAC = 0.42
# sweep segment durations [s]: ramp to min, hold, ramp to max, hold, ramp to min, hold, ramp home, hold
SEG = [("ramp", 0.5), ("hold_min0", 0.4), ("ramp", 1.0), ("hold_max", 0.4),
       ("ramp", 1.0), ("hold_min", 0.4), ("ramp", 0.5), ("hold_home", 0.2)]
FPS = 30


def native(m, jid, x):
    """joint coordinate -> (value, unit) in deg or mm."""
    if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_SLIDE:
        return x * 1000.0, "mm"
    return math.degrees(x), "deg"


def body_aabb(m, d, names):
    lo = np.full(3, np.inf)
    hi = -lo
    for gi in range(m.ngeom):
        if m.geom_group[gi] not in VIS_GROUPS or m.body(m.geom_bodyid[gi]).name not in names:
            continue
        mid = m.geom_dataid[gi]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = d.geom_xpos[gi] + v @ d.geom_xmat[gi].reshape(3, 3).T
        lo = np.minimum(lo, w.min(0))
        hi = np.maximum(hi, w.max(0))
    return lo, hi


def fit_camera(m, lo, hi, az, el, W, H, margin=1.15):
    """Free camera looking at the box centre; distance so the box fits (approx.)."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    c = 0.5 * (lo + hi)
    cam.lookat[:] = c
    cam.azimuth, cam.elevation = az, el
    tv = math.tan(math.radians(m.vis.global_.fovy) / 2)
    th = tv * W / H
    # project the box half-extents onto the camera's right/up axes
    a, e = math.radians(az), math.radians(el)
    fwd = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])]) - c
    hr = np.abs(corners @ right).max()
    hu = np.abs(corners @ up).max()
    depth = np.abs(corners @ fwd).max()
    cam.distance = margin * max(hr / th, hu / tv) + 0.5 * depth
    return cam


def vis_option():
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    for gg in VIS_GROUPS:
        opt.geomgroup[gg] = 1
    return opt


def fourbar_points(m, d, output, nf):
    """world points [m] of the four-bar from the simulation state: output pivot O and servo S
    (joint anchors), output pin B (joint anchor, on the pushrod), horn pin from the crank side
    A_c and from the pushrod side A_p (the loop-closing pin's two sites)."""
    jp = lambda n: d.xanchor[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)].copy()
    sp = lambda n: d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)].copy()
    return dict(O=jp(output), S=jp(nf["servo"]), B=jp(nf["out_pin"]),
                A_c=sp(nf["horn"] + " @parent"), A_p=sp(nf["horn"] + " @child"))


def render_inset(r, m, d, cam, opt, output, nf, width=0.0012):
    """All meshes faded; the four-bar drawn as capsules between the simulated joint
    anchors / pin sites (scene-only, the model is untouched)."""
    r.update_scene(d, camera=cam, scene_option=opt)
    scn = r.scene
    for i in range(scn.ngeom):
        if scn.geoms[i].objtype == mujoco.mjtObj.mjOBJ_GEOM:
            scn.geoms[i].rgba[3] = nf["fade"]
    P = fourbar_points(m, d, output, nf)
    segs = [("ground", P["O"], P["S"]), ("crank", P["S"], P["A_c"]),
            ("pushrod", P["A_p"], P["B"]), ("rocker", P["B"], P["O"])]

    def add(kind, rgba, size, a=None, b=None, pos=None):
        if scn.ngeom >= scn.maxgeom:
            return
        gm = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(gm, kind, np.array([size, 0, 0]), np.zeros(3), np.eye(3).ravel(),
                            np.asarray(rgba, np.float32))
        if a is not None:
            mujoco.mjv_connector(gm, mujoco.mjtGeom.mjGEOM_CAPSULE, size, a, b)
        else:
            gm.pos[:] = pos
        scn.ngeom += 1

    for nm, a, b in segs:
        add(mujoco.mjtGeom.mjGEOM_CAPSULE, LINK_RGBA[nm], width, a, b)
    for k in ("O", "S", "B"):
        add(mujoco.mjtGeom.mjGEOM_SPHERE, (0.1, 0.1, 0.1, 1), 2.2 * width, pos=P[k])
    add(mujoco.mjtGeom.mjGEOM_SPHERE, (0.1, 0.8, 0.2, 1), 2.2 * width, pos=P["A_c"])
    add(mujoco.mjtGeom.mjGEOM_SPHERE, (0.9, 0.0, 0.9, 1), 1.6 * width, pos=P["A_p"])
    return r.render()


def fourbar_camera(m, d, output, nf, W, H):
    P = fourbar_points(m, d, output, nf)
    pts = np.array(list(P.values()))
    return fit_camera(m, pts.min(0) - 0.004, pts.max(0) + 0.004, nf["az"], nf["el"], W, H, margin=1.65)


def paste_inset(img, ins, title, border=4):
    """inset into the bottom-right corner of img, with a dark border and a title"""
    out = img.copy()
    h, w = ins.shape[:2]
    H, W = out.shape[:2]
    y0, x0 = H - h - 16, W - w - 16
    out[y0 - border:y0 + h + border, x0 - border:x0 + w + border] = 40
    out[y0:y0 + h, x0:x0 + w] = ins
    im = Image.fromarray(out)
    ImageDraw.Draw(im).text((x0 + 10, y0 + 8), title, font=ImageFont.truetype(FONT, 18),
                            fill=(20, 20, 20), stroke_width=2, stroke_fill=(255, 255, 255))
    return np.asarray(im)


def label(img, lines, size=30):
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    f0 = ImageFont.truetype(FONT_B, size)
    f1 = ImageFont.truetype(FONT, int(size * 0.7))
    y = 16
    for i, t in enumerate(lines):
        f = f0 if i == 0 else f1
        dr.text((20, y), t, font=f, fill=(20, 20, 20), stroke_width=3, stroke_fill=(255, 255, 255))
        y += int((size if i == 0 else size * 0.7) * 1.35)
    return np.asarray(im)


def pin_pairs(m):
    """[(pin name, site id @parent, site id @child)] from the model's loop-pin sites."""
    out = []
    for i in range(m.nsite):
        nm = m.site(i).name
        if nm.endswith(" @parent"):
            pin = nm[: -len(" @parent")]
            out.append((pin, i, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, pin + " @child")))
    assert all(c >= 0 for _, _, c in out)
    return out


class PinCheck:
    """Worst |site@parent - site@child| per loop pin [mm], overall and at the ends of holds."""

    def __init__(self, m):
        self.pairs = pin_pairs(m)
        n = len(self.pairs)
        self.worst = np.zeros(n)
        self.where = [""] * n
        self.worst_hold = np.zeros(n)

    def update(self, d, tag, hold=False):
        a = np.array([p for _, p, _ in self.pairs])
        b = np.array([c for _, _, c in self.pairs])
        e = np.linalg.norm(d.site_xpos[a] - d.site_xpos[b], axis=1) * 1000.0
        i = e > self.worst
        self.worst[i] = e[i]
        for k in np.nonzero(i)[0]:
            self.where[k] = tag
        if hold:
            self.worst_hold = np.maximum(self.worst_hold, e)

    def report(self, tol):
        rows = [dict(pin=n, worst_mm=float(w), at=wh, worst_hold_end_mm=float(h), ok=bool(w <= tol))
                for (n, _, _), w, wh, h in zip(self.pairs, self.worst, self.where, self.worst_hold)]
        print(f"\nLoop closure (loop-closing pin centre from both bodies; tol {tol} mm)")
        print(f"{'pin':22s} {'worst [mm]':>11s} {'hold end [mm]':>13s}  where")
        for r in rows:
            print(f"{r['pin']:22s} {r['worst_mm']:11.5f} {r['worst_hold_end_mm']:13.6f}  {r['at']}"
                  f"{'' if r['ok'] else '   FAIL'}")
        return rows


def smooth(a, b, s):
    return a + (b - a) * 0.5 * (1 - math.cos(math.pi * min(max(s, 0.0), 1.0)))


# ------------------------------------------------------------------ diagnostic mode
HIGHLIGHT = np.array([1.0, 0.25, 0.0, 1.0])   # bright orange
SHELL_ALPHA = 0.3
ALL_ALPHA = 0.12        # when every non-moving body is see-through, layers stack up: go lighter
EYES = {"Gaze pitch L", "Gaze pitch R"}
MOUTH = {"Upper lip", "Lower lip", "Corner L", "Corner R"}


def diag_view(nm, skull):
    """channel -> (bodies to frame, azimuth, elevation, margin, transparent bodies).
    For corners and lips "all" = every body outside the highlighted set: besides the face
    shell, the corner sliders and lip linkages also hide these 2-3 mm motions."""
    if nm in ("Yaw table pivot", "Pitch hinge", "Neck roll servo"):
        return skull, 125.0, -12.0, 1.1, set()
    if nm.startswith("Gaze") or nm.startswith("Blink"):
        return EYES, 90.0, 0.0, 1.15, set()
    if nm.startswith("Brow"):
        return {nm}, 90.0, 0.0, 1.6, set()
    if nm == "Jaw":
        return {"Jaw"}, 150.0, -5.0, 1.4, set()
    if nm.startswith("Corner"):
        return {nm}, 90.0, 0.0, 1.7, "all"
    # Upper / Lower lip move along -y: look from the side
    return {nm}, 180.0, 0.0, 1.5, "all"


def body_points(m, max_pts=400):
    """Body-frame sample points (visual mesh vertices) per body id."""
    pts = {}
    for b, gis in vis_geoms(m).items():
        per = []
        for gi in gis:
            mid = m.geom_dataid[gi]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[gi])
            per.append(m.geom_pos[gi] + v @ R.reshape(3, 3).T)      # body frame
        v = np.concatenate(per)
        if len(v) > max_pts:
            v = v[np.linspace(0, len(v) - 1, max_pts).astype(int)]
        pts[b] = v
    return pts


def vis_geoms(m):
    """{body id: [visual mesh geom ids]} (groups VIS_GROUPS, pupil markers excluded)."""
    out = {}
    for gi in range(m.ngeom):
        if (m.geom_group[gi] not in VIS_GROUPS or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH
                or m.geom(gi).name.endswith("pupil marker")):
            continue
        out.setdefault(int(m.geom_bodyid[gi]), []).append(gi)
    return out


def subtree(m, root):
    out = {root}
    for b in range(1, m.nbody):
        x = b
        while x > 0:
            if x == root:
                out.add(b)
                break
            x = m.body_parentid[x]
    return out


def linkage_bodies(m):
    """{output body id: set of body ids of its linkage}: bodies of the passive joints tied to an
    actuated output joint through <equality joint> couplings (transitively: a neck pushrod is
    coupled to the crank, which is coupled to the output)."""
    adj = {}
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0:
            j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            adj.setdefault(j1, set()).add(j2)
            adj.setdefault(j2, set()).add(j1)
    out = {}
    for i in range(m.nu):
        jo = int(m.actuator_trnid[i, 0])
        seen, stack = {jo}, [jo]
        while stack:
            for k in adj.get(stack.pop(), ()):
                if k not in seen:
                    seen.add(k)
                    stack.append(k)
        out[int(m.jnt_bodyid[jo])] = {int(m.jnt_bodyid[k]) for k in seen if k != jo}
    return out


def run_diag(a):
    m = mujoco.MjModel.from_xml_path(str(a.model))
    assert any(m.geom(g).name.endswith("pupil marker") for g in range(m.ngeom)), \
        "model has no pupil markers: rebuild it with build_mjcf.py"
    d = mujoco.MjData(m)
    names = [m.actuator(i).name for i in range(m.nu)]
    jids = [m.actuator_trnid[i, 0] for i in range(m.nu)]
    qadr = [m.jnt_qposadr[j] for j in jids]
    cr = m.actuator_ctrlrange.copy()
    home = np.clip(0.0, cr[:, 0], cr[:, 1])
    opt = vis_option()
    W, H = a.width, a.height
    all_bodies = {m.body(i).name for i in range(1, m.nbody)}
    skull = all_bodies - {"Neck base", "Yaw table", "Yaw motor crank", "Yaw pushrod",
                          "Pitch carrier", "Pitch motor crank", "Pitch pushrod"}
    vis_geom = vis_geoms(m)
    rgba0 = m.geom_rgba.copy()
    pts = body_points(m)
    links = linkage_bodies(m)
    bname = {b: m.body(b).name for b in range(1, m.nbody)}
    spf = int(round(1.0 / (FPS * m.opt.timestep)))

    mp4 = a.outdir / "face_c_sweep_diag.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], stdin=subprocess.PIPE)
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = home
    for _ in range(int(0.5 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    report = []
    with mujoco.Renderer(m, H, W) as r:
        for k, (nm, j, adr) in enumerate(zip(names, jids, qadr)):
            out_body = m.jnt_bodyid[j]
            frame, az, el, margin, transp = diag_view(nm, skull)
            # camera framed at the segment's start pose
            lo, hi = body_aabb(m, d, frame)
            if nm in ("Upper lip", "Lower lip"):
                hi[1] = lo[1] + 0.030          # front 30 mm (tip and bond land), not the whole stem
            cam = fit_camera(m, lo, hi, az, el, W, H, margin=margin)
            m.geom_rgba[:] = rgba0
            # neck: highlight the output body; face: the moving subtree (e.g. eye for gaze yaw)
            hl = {out_body} if nm in NECK else subtree(m, out_body)
            alpha = SHELL_ALPHA
            if transp == "all":
                transp = {bname[b] for b in vis_geom if b not in hl}
                alpha = ALL_ALPHA
            for b in transp:
                for g in vis_geom[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)]:
                    m.geom_rgba[g, 3] = alpha
            for b in hl:
                for g in vis_geom.get(b, []):
                    m.geom_rgba[g] = HIGHLIGHT
            # displacement tracking, relative to the segment's start pose
            ref = {b: d.xpos[b] + p @ d.xmat[b].reshape(3, 3).T for b, p in pts.items()}
            disp = {b: 0.0 for b in pts}
            lo_c, hi_c = cr[k]
            seq = [home[k], lo_c, lo_c, hi_c, hi_c, lo_c, lo_c, home[k], home[k]]
            step = 0
            for si, (tag, dur) in enumerate(SEG):
                n = int(round(dur / m.opt.timestep))
                for i in range(n):
                    d.ctrl[k] = smooth(seq[si], seq[si + 1], (i + 1) / n)
                    mujoco.mj_step(m, d)
                    step += 1
                    if step % spf:
                        continue
                    for b, p in pts.items():
                        w = d.xpos[b] + p @ d.xmat[b].reshape(3, 3).T
                        disp[b] = max(disp[b], float(np.linalg.norm(w - ref[b], axis=1).max()))
                    r.update_scene(d, camera=cam, scene_option=opt)
                    cv, u = native(m, j, d.ctrl[k])
                    qv, _ = native(m, j, d.qpos[adr])
                    lines = [f"{k + 1}/{m.nu}  {nm}   [diagnostic]",
                             f"cmd {cv:+7.2f} {u}   actual {qv:+7.2f} {u}",
                             f"orange = {', '.join(sorted(bname[b] for b in hl))}"
                             + (f";  all other bodies at alpha {alpha}" if len(transp) > 2 else "")]
                    ff.stdin.write(label(r.render(), lines).tobytes())
            # expected: the output's subtree plus its own linkage (servo horn, rods, couplers, neck
            # crank/pushrod) and their subtrees
            expected = set(subtree(m, out_body))
            for lb in links.get(out_body, ()):
                expected |= set(subtree(m, lb))
            moved = sorted(((bname[b], disp[b] * 1000.0) for b in disp if disp[b] * 1000.0 > a.move_tol),
                           key=lambda x: -x[1])
            anc = set()
            x = m.body_parentid[out_body]
            while x > 0:
                anc.add(x)
                x = m.body_parentid[x]
            # an ancestor output's linkage moves with that ancestor's reaction too
            for ab in list(anc):
                anc |= links.get(ab, set())
            bid = lambda b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)  # noqa: E731
            # ancestors move only by reaction through their (compliant) servos: reported, not flagged
            reaction = [(b, v) for b, v in moved if bid(b) in anc]
            unexpected = [(b, v) for b, v in moved if bid(b) not in expected and bid(b) not in anc]
            still_in_subtree = [bname[b] for b in expected if b in disp and disp[b] * 1000.0 <= a.move_tol]
            report.append(dict(channel=nm, output_body=bname[out_body], moved_mm=dict(moved),
                               unexpected=dict(unexpected), ancestor_reaction_mm=dict(reaction),
                               subtree_not_moved=still_in_subtree,
                               max_other_mm=max((disp[b] * 1000.0 for b in disp if b not in expected and b not in anc),
                                                default=0.0)))
            print(f"  swept {nm}")
    m.geom_rgba[:] = rgba0
    ff.stdin.close()
    ff.wait()
    print(f"wrote {mp4}")

    print(f"\nBodies moved per channel (max world displacement of visual-mesh points over the sweep,"
          f" threshold {a.move_tol} mm)")
    for rr in report:
        mv = rr["moved_mm"]
        ok = "OK" if not rr["unexpected"] else "UNEXPECTED: " + ", ".join(f"{b} {v:.3f}" for b, v in rr["unexpected"].items())
        print(f"{rr['channel']:16s} {len(mv) - len(rr['ancestor_reaction_mm']):2d} bodies  {ok}   (max in unrelated bodies {rr['max_other_mm']:.4f} mm)")
        if rr["ancestor_reaction_mm"]:
            print(f"{'':18s}ancestor reaction (servo compliance): "
                  + ", ".join(f"{b} {v:.4f}" for b, v in rr["ancestor_reaction_mm"].items()))
        if rr["channel"] in ("Yaw table pivot", "Pitch hinge", "Neck roll servo"):
            items = [(b, v) for b, v in mv.items() if b not in rr["ancestor_reaction_mm"]]
            print(f"{'':18s}whole head subtree; largest {items[0][0]} {items[0][1]:.1f}, "
                  f"smallest {items[-1][0]} {items[-1][1]:.1f} mm (full list in json)")
        else:
            print(f"{'':18s}" + ", ".join(f"{b} {v:.2f}" for b, v in mv.items()))
        if rr["subtree_not_moved"]:
            print(f"{'':18s}subtree bodies below threshold: {', '.join(rr['subtree_not_moved'])}")
    (a.outdir / "face_c_motion.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {a.outdir / 'face_c_motion.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=P.MODEL, type=Path)
    ap.add_argument("--linked", default=P.LINKED, type=Path, help="linked-joints.json (compound check)")
    ap.add_argument("--outdir", default=P.OUT, type=Path)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--diag", action="store_true", help="diagnostic sweep only (see docstring)")
    ap.add_argument("--move-tol", type=float, default=0.01, help="--diag: 'moved' threshold [mm]")
    ap.add_argument("--pin-tol", type=float, default=0.05, help="loop-closure tolerance [mm]")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    if a.diag:
        run_diag(a)
        return

    m = mujoco.MjModel.from_xml_path(str(a.model))
    d = mujoco.MjData(m)
    linked = json.loads(a.linked.read_text())
    names = [m.actuator(i).name for i in range(m.nu)]
    jids = [m.actuator_trnid[i, 0] for i in range(m.nu)]
    qadr = [m.jnt_qposadr[j] for j in jids]
    cr = m.actuator_ctrlrange.copy()
    home = np.clip(0.0, cr[:, 0], cr[:, 1])
    print(f"loaded {a.model}: nbody={m.nbody} njnt={m.njnt} nu={m.nu} "
          f"mass={m.body_mass.sum():.3f} kg dt={m.opt.timestep}")

    opt = vis_option()
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    all_bodies = {m.body(i).name for i in range(1, m.nbody)}
    head = all_bodies - {"Neck base", "Yaw table", "Yaw motor crank", "Yaw pushrod"}
    skull = head - {"Pitch carrier", "Pitch motor crank", "Pitch pushrod"}

    # ---------------- 1. sweep video ----------------
    W, H = a.width, a.height
    lo, hi = body_aabb(m, d, skull)
    cam34 = fit_camera(m, lo, hi, 125.0, -12.0, W, H, margin=1.1)
    spf = int(round(1.0 / (FPS * m.opt.timestep)))
    mp4 = a.outdir / "face_c_sweep.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)], stdin=subprocess.PIPE)
    table = []
    pins = PinCheck(m)
    # neck four-bar insets: fixed camera framed on the four-bar links at neutral
    IW, IH = int(W * INSET_FRAC) // 2 * 2, int(H * INSET_FRAC) // 2 * 2
    inset_cam = {}
    mujoco.mj_forward(m, d)
    for c, nf in NECK_FOURBAR.items():
        if c in names:
            inset_cam[c] = fourbar_camera(m, d, c, nf, IW, IH)
    rin = mujoco.Renderer(m, IH, IW)
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = home
    for _ in range(int(0.5 / m.opt.timestep)):   # settle gravity sag at home, not recorded
        mujoco.mj_step(m, d)
    step = 0
    with mujoco.Renderer(m, H, W) as r:
        for k, (nm, j, adr) in enumerate(zip(names, jids, qadr)):
            lo_c, hi_c = cr[k]
            h0 = home[k]
            pts = [h0, lo_c, lo_c, hi_c, hi_c, lo_c, lo_c, h0, h0]
            held = {}
            peak = [np.inf, -np.inf]
            others = [i for i in range(m.nu) if i != k]
            xtalk = np.zeros(m.nu)
            q_start = d.qpos[qadr].copy()
            for si, (tag, dur) in enumerate(SEG):
                n = int(round(dur / m.opt.timestep))
                for i in range(n):
                    d.ctrl[k] = smooth(pts[si], pts[si + 1], (i + 1) / n)
                    mujoco.mj_step(m, d)
                    step += 1
                    pins.update(d, f"sweep {nm} {tag} t={(i + 1) * m.opt.timestep:.3f}s",
                                hold=tag.startswith("hold") and i == n - 1)
                    q = d.qpos[adr]
                    peak = [min(peak[0], q), max(peak[1], q)]
                    dev = np.abs(d.qpos[qadr] - q_start)
                    xtalk[others] = np.maximum(xtalk[others], dev[others])
                    if step % spf == 0:
                        r.update_scene(d, camera=cam34, scene_option=opt)
                        cv, u = native(m, j, d.ctrl[k])
                        qv, _ = native(m, j, q)
                        lv, _ = native(m, j, lo_c)
                        hv, _ = native(m, j, hi_c)
                        frame = r.render()
                        lines = [f"{k + 1}/{m.nu}  {nm}",
                                 f"cmd {cv:+7.2f} {u}   actual {qv:+7.2f} {u}",
                                 f"range {lv:+.1f} .. {hv:+.1f} {u}" + RANGE_NOTE.get(nm, "")]
                        if nm in inset_cam:
                            nf = NECK_FOURBAR[nm]
                            sj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nf["servo"])
                            lines.append(f"servo crank ({nf['servo']}) "
                                         f"{math.degrees(d.qpos[m.jnt_qposadr[sj]]):+7.2f} deg")
                            ins = render_inset(rin, m, d, inset_cam[nm], opt, nm, nf)
                            frame = paste_inset(frame, ins, "four-bar: crank orange, rod red, output blue")
                        img = label(frame, lines)
                        ff.stdin.write(img.tobytes())
                if tag.startswith("hold"):
                    held[tag] = d.qpos[adr]
            # cross-talk on other joints in their native units (deg or mm)
            xt = max(((native(m, jids[i], xtalk[i])[0], names[i]) for i in others), key=lambda x: x[0])
            table.append(dict(channel=nm, unit=native(m, j, 0)[1],
                              cmd_min=native(m, j, lo_c)[0], cmd_max=native(m, j, hi_c)[0],
                              reached_min=native(m, j, held["hold_min"])[0],
                              reached_max=native(m, j, held["hold_max"])[0],
                              peak_min=native(m, j, peak[0])[0], peak_max=native(m, j, peak[1])[0],
                              home_after=native(m, j, held["hold_home"])[0],
                              max_crosstalk=xt[0], crosstalk_joint=xt[1]))
            print(f"  swept {nm}")
    rin.close()
    ff.stdin.close()
    ff.wait()
    print(f"wrote {mp4} ({step * m.opt.timestep:.1f} s)")

    # ---------------- 2. close-ups at kinematic neutral ----------------
    CW, CH = 1600, 1000
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    groups = {
        "closeup_eyes": {"Gaze pitch L", "Gaze pitch R", "Gaze yaw L", "Gaze yaw R",
                         "Blink L", "Blink R", "Brow L", "Brow R"},
        "closeup_mouth": {"Upper lip", "Lower lip", "Corner L", "Corner R"},
    }
    with mujoco.Renderer(m, CH, CW) as r:
        for fn, bset in groups.items():
            lo, hi = body_aabb(m, d, bset)
            if fn == "closeup_mouth":
                # corner groups carry long guide stems up to the cheeks: take x from the
                # corners but y/z from the lip lands only
                # (mouth slot: from the bottom of the lower lip to the lowest upper-lip point)
                ul, _ = body_aabb(m, d, {"Upper lip"})
                ll, lh = body_aabb(m, d, {"Lower lip"})
                lo[1:] = np.minimum(ul, ll)[1:]
                hi[1] = lh[1]
                hi[2] = max(lh[2], ul[2])
            cam = fit_camera(m, lo, hi, 90.0, -5.0, CW, CH, margin=1.25)
            r.update_scene(d, camera=cam, scene_option=opt)
            img = label(r.render(), [fn.replace("closeup_", "").title() + " close-up, neutral (qpos = 0)",
                                     "front view"], size=34)
            Image.fromarray(img).save(a.outdir / f"{fn}.png")
            print(f"wrote {a.outdir / (fn + '.png')}")

        # ---------------- 3. compound max ----------------
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        lo, hi = body_aabb(m, d, skull)
        PW = 1200
        panels = []
        cam = fit_camera(m, lo, hi, 90.0, -5.0, PW, CH, margin=1.05)
        with mujoco.Renderer(m, CH, PW) as rr:
            rr.update_scene(d, camera=cam, scene_option=opt)
            panels.append(label(rr.render(), ["Neutral (front)", "reference"], size=34))
        mujoco.mj_resetData(m, d)
        d.ctrl[:] = home
        facial = [i for i, nm in enumerate(names) if nm not in NECK]
        for i in facial:
            d.ctrl[i] = cr[i, 1]
        n = int(1.0 / m.opt.timestep)
        for i in range(n):
            mujoco.mj_step(m, d)
            pins.update(d, f"compound max t={(i + 1) * m.opt.timestep:.3f}s", hold=i == n - 1)
        for az, el, tag in ((90.0, -5.0, "front"), (125.0, -15.0, "3/4")):
            cam = fit_camera(m, lo, hi, az, el, PW, CH, margin=1.05)
            with mujoco.Renderer(m, CH, PW) as rr:
                rr.update_scene(d, camera=cam, scene_option=opt)
                panels.append(label(rr.render(), [f"13 facial channels at max ({tag})",
                                                  "neck neutral, settled 1 s with gravity"], size=34))
        Image.fromarray(np.concatenate(panels, axis=1)).save(a.outdir / "compound_max.png")
        print(f"wrote {a.outdir / 'compound_max.png'}")
        comp = {}
        for i in facial:
            v, u = native(m, jids[i], d.qpos[qadr[i]])
            comp[names[i]] = dict(reached=v, unit=u, cmd=native(m, jids[i], cr[i, 1])[0],
                                  fusion=linked["compound"][names[i]])

    # ---------------- 4. table ----------------
    print("\nIsolated sweeps (reached = position at end of 0.4 s hold; peak = extreme over the sweep)")
    print(f"{'channel':16s} {'unit':4s} {'commanded':>17s} {'reached':>17s} {'peak':>17s} "
          f"{'err min/max':>15s} {'home after':>10s}  max cross-talk")
    for t in table:
        print(f"{t['channel']:16s} {t['unit']:4s} {t['cmd_min']:+8.3f}..{t['cmd_max']:+7.3f} "
              f"{t['reached_min']:+8.3f}..{t['reached_max']:+7.3f} {t['peak_min']:+8.3f}..{t['peak_max']:+7.3f} "
              f"{t['reached_min'] - t['cmd_min']:+7.3f}/{t['reached_max'] - t['cmd_max']:+7.3f} "
              f"{t['home_after']:+10.3f}  {t['max_crosstalk']:.3f} ({t['crosstalk_joint']})")
    print("\nCompound (all 13 facial at max, settled 1 s)")
    print(f"{'channel':16s} {'unit':4s} {'commanded':>9s} {'reached':>9s} {'Fusion':>9s}")
    for nm, c in comp.items():
        print(f"{nm:16s} {c['unit']:4s} {c['cmd']:9.3f} {c['reached']:9.3f} {c['fusion']:9.3f}")
    loops = pins.report(a.pin_tol)
    (a.outdir / "face_c_ranges.json").write_text(json.dumps(dict(isolated=table, compound=comp,
                                                                 loop_closure=dict(tol_mm=a.pin_tol, pins=loops)),
                                                            indent=1) + "\n")
    print(f"wrote {a.outdir / 'face_c_ranges.json'}")
    bad = [r["pin"] for r in loops if not r["ok"]]
    if bad:
        raise SystemExit(f"loop closure FAILED (> {a.pin_tol} mm): {', '.join(bad)}")


if __name__ == "__main__":
    main()
