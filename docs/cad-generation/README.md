# How to reproduce the VERA serviceable head

This guide covers the **blush-free, original-shutter head** at [`886e589` on `xingruic/cad`](https://github.com/Akshaj1234512/vera/tree/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head). The release has 558 named components in 37 rigid motion groups, 46 assembly joints, 13 facial servo inputs and three neck axes. A joint count includes passive pivots. A component count includes hardware and separate design features.

> **Choose the right starting point.** For a clean video-to-STEP run, use the [source kit](#run-the-self-contained-source-kit). The two kit downloads are companion files, separate from this Git checkout. To inspect the exact published assembly, follow sections 1–2. The release contains a neck placement error described below.

| What you want to do | Where to start |
| --- | --- |
| Reproduce the authored head from the original video | Start with the [kit recipe](#run-the-self-contained-source-kit). No predecessor assembly is needed. |
| Inspect the moving assembly | Open [VERA • serviceable servo head in Fusion](https://berkeley7589.autodesk360.com/g/projects/202611171171308251/data/dXJuOmFkc2sud2lwcHJvZDpmcy5mb2xkZXI6Y28uSWluRnhBSU9SWk9JZ1VSQmZJbUZyZw/dXJuOmFkc2sud2lwcHJvZDpkbS5saW5lYWdlOkx2VWtVSzMtU2FLcnAtbi1TZUVPcVE) with team access. The [receipt](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/Fusion.json) records version 2. |
| Obtain the exact neutral solids and rerun checks | Follow sections 1–2. The branch has everything needed for these checks. |
| Generate a new STEP from released solids | Follow section 3. It reuses the unchanged geometry and replaces 77 parts by name. |
| Regenerate mounts, grommets and cables from parameters | Follow section 4. Generate the 513-component predecessor with the kit or use the archived copy. |
| Change the character, photos, kinematics or Fusion links | Read sections 5–7 before editing. These need additional design history or a Fusion environment. |

**Keep the two designs separate.** `cad/vera-hero-blush/` is a later integration study. Leave its inlays, wiring, driver and manifests out of this build. The older `articulated-head/VERA articulated face v10.f3z` in Git is an earlier mechanism study. Importing the release STEP gives neutral geometry. The native joint graph and external references live in Fusion.

## Run the self-contained source kit

Use the companion `VERA-rebuild-kit.zip` and the original `hero-concept.mp4` (SHA-256 `eccee04338cac48cbffae5d83519abde2013b7930441c0e2de21a1ac9b633a3d`). The kit is distributed separately from the release. No previous VERA STEP, mesh, camera file, authoring checkout, Blender scene, Autodesk cache or Fusion login is required. Keep the two included Hitec supplier files under `cad/vera-full-servo-face/vendor/` because sub-body order matters.

**Neck warning.** Treat the historical export as a comparison artifact. Both legacy neck motor cases occupy X −10 to 10, Y −3.5 to 36.5 and Z −160 to −120 mm. The legacy importer applied a shared offset to individually centered V5 solids without restoring their individual origins. The two pitch bearings were absent as individual inputs. A joint closure test can miss this. For comparison the recipe preserves the old convention. It also writes `cad/vera-servo-frame-roll/Neck origin study.step` with the individual placements restored and bearings included. Do not use either as a fabrication release.

### Start in a fresh folder

Use Apple silicon macOS, Python 3.13.14 and Apple's Command Line Tools for a C++17 compiler. Allow several GB for intermediates. The optional offline library pack targets this OS, CPU and Python ABI. It excludes the interpreter and compiler. Place the video and archives together in a new directory and run the following from it.

```sh
set -eu
INPUT="$PWD"
RUN=$(mktemp -d)
mkdir -p "$RUN/home/Downloads" "$RUN/tmp"
cp "$INPUT/hero-concept.mp4" "$RUN/home/Downloads/"
unzip -q "$INPUT/VERA-rebuild-kit.zip" -d "$RUN/work"
cd "$RUN/work"
shasum -a 256 -c SHA256SUMS
python3.13 -m venv --without-pip "$RUN/env"
if test -f "$INPUT/python313-macos-arm64.zip"
then
    unzip -q "$INPUT/python313-macos-arm64.zip" -d "$RUN/env/lib/python3.13/site-packages"
else
    uv pip install --python "$RUN/env/bin/python" -r requirements.txt
fi
export HOME="$RUN/home" TMPDIR="$RUN/tmp/" PYTHONNOUSERSITE=1
export PATH="$RUN/env/bin:/usr/bin:/bin"
echo "$RUN"
python -u build.py > build.log 2>&1
python -u checks.py > checks.log 2>&1
shasum -a 256 "cad/vera-serviceable-head/Serviceable hero head.step" cad/vera-serviceable-head/mechanisms.json
```

For a blind test, additionally enforce isolation at the OS level. Changing HOME alone cannot block reads. Install dependencies first, allow only the kit and footage as design inputs and block the host home, Autodesk directories, unrelated temporary directories, external services and loopback. Freeze and hash the candidate before making the reference geometry accessible.

### Rebuild sequence

`build.py` launches each program in its own interpreter. Several modules write files when imported. Use a disposable copy. Follow `build.log` for script paths and elapsed seconds. Resume an interrupted job at a clean boundary using `python -u build.py PHASE`. For changed inputs or a partially written phase, start with a new copy. The service stage must start without an old service mesh or wiring manifest.

| Phase | Generated data and checks |
| --- | --- |
| `start` | Hash the clip, track all four heads, register cropped views and rebuild the 140-part surface study followed by the crown and jaw. `camera.py` uses SciPy least squares for yaw, elevation, roll, scale and origin with a 900 mm distance prior. It replaces the undocumented camera command. |
| `neck` | Rebuild V5 neck primitives, holes, levers, shafts, mounts and roll hardware with build123d. Export the placement study separately. |
| `temples` | Add guards, cut reliefs, fit neutral brow contours and record pivot axes. |
| `returns` | Fit the temple, bearing pockets, canthus and lower-lid returns. |
| `finish` | Fair the skin, split plates, cut cheek rims and measure seam stations before fitting the saddle. Verify material orientation after STEP reimport. This stage has 295 entries. |
| `drives` | Generate the jaw fixture and 349-entry articulated predecessor. Cut liners from generated tools and jaw geometry, finish the interfaces and assemble the 513-component predecessor. |
| `service` | Rebuild mounts, verify liner-to-yaw-servo clearance, cut grommets and construct the harness and terminal card. Reimport the neutral assembly and test names, groups, changed solids and facial linkage closure. |

**Video and design inputs.** The video supplies images and optical tracks. `concept/hero-head/sculpt.py`, the crop windows and landmarks in `observations.py`, manual silhouettes, feature traces and panel equations encode prior design work. Camera residuals measure registration in cropped pixels. They cannot establish whole-head accuracy in millimetres. Frame 24 participated in later fits. It is unsuitable as an independent whole-head validation frame.

Servo placements, axes, clearances, selected contact names in `liner-tools.json`, mounting routes and harness paths are engineering inputs. Re-evaluate contact names and paths after moving an actuator. A different video needs new picks, contour work and design review.

**Liner regression.** A kernel cut can return a valid solid while leaving the yaw motor inside the liner. At service build time, `wiring/reseat.py` checks both reimported yaw cases and remachines a missed seat from the generated case outline. `meshgap.cpp` measures triangle-to-triangle separation, capped at 1 mm. A measured gap of 0.30 mm or less after export stops the build. The 0.30 mm threshold is a software regression check, not a manufacturing tolerance. Check the actual case tolerances and moving assemblies separately.

**Brow leads.** A saved world-space path can put the cable inside a refitted servo. Recompute the first two brow spline points from the new case outlet and its outward tangent, 0.85 mm apart. Keep the remaining control points fixed. Run the full hardware contact check as well as the sampled centreline test because the latter skips the first 2 mm at the motor.

### Outputs and limits

- `cad/vera-serviceable-head/Serviceable hero head.step` is neutral. `mechanisms.json` carries the motion graph. `review/step-reimport.json` reports checked components and closure residuals. Compare signed names, group, bounds, centroid, volume and motion definitions. STEP headers, entity ordering and solver rounding can vary.
- `checks.py` exercises facial endpoint closure, stripped-carrier access, mount motion, cable samples, rear card and tool access. The kit uses the bundled triangle tester at zero translation for static contacts in place of VTK. `python -u checks.py --solid` adds the slower seating test. These tests do not validate a physical teardown, insulation fatigue or moving neck.
- Optional `python split_groups.py` stages one STEP per group in `link-sources/`. Separate Fusion documents, links and joints require a new study. The included `native.py` helper requires Fusion and an explicitly supplied study document and service manifest. The offline recipe does not call it. The cloud assembly and original studio shaders remain separate.

### Repeating the macOS isolation test

With the three inputs together in a new directory, use the same Apple silicon Homebrew Python 3.13 installation and a system with /usr/bin/sandbox-exec. These commands are an alternative to the manual build above. Each invocation creates a new private trial directory and prints the path. The preflight checks the input hash, imports, absence of prior STEP and mesh files, blocked directories and blocked Fusion loopback. It needs permission to run the macOS sandbox. The restrictions apply to processes launched by this script. They do not isolate other tools in the agent session.

```sh
unzip -p VERA-rebuild-kit.zip isolate-macos.sh > isolate-macos.sh
sh isolate-macos.sh --preflight
sh isolate-macos.sh
```

### Check the companion files

The separate source ZIP contains the scripts, the two unplaced supplier components and a SHA-256 inventory. The Python archive contains the 60 pinned libraries for the offline installation. Retain the source and package license notices.

| File | SHA-256 |
| --- | --- |
| `VERA-rebuild-kit.zip` | `53b748c5b52a2db51f40e19b3fbfaf67c3a01ec0cd1db93c4d5bfe1dc389a609` |
| `python313-macos-arm64.zip` | `674ea43d641d3b5c19569342abb992217f6827d04527ed404f2d7db1d47d5104` |

The kit and its comparison tools use compatible, separate paths. Freeze the candidate STEP and mechanism manifest, then follow `comparison/README.md` outside the generation directory. The reference is the STEP unzipped from section 1. Compare both models through the candidate cameras, with the same tessellation and lighting. A mask overlap between two STEP projections is a reproducibility metric. It does not establish that either face matches the artist's character.

## 1. Get an isolated working copy

The commands below use a macOS shell with Git, Python, `unzip` and a C++17 compiler. On the original Mac the Python environments were separate to keep OpenCascade and VTK dependencies independent. The examples use the observed versions. The archived release lacks a complete environment lockfile. The separate generation kit includes its own pinned dependencies. Use matching Python builds and wheels for your machine.

Run in a new directory. If you already have the repo, start at `cd vera` with the appropriate path. `git archive` reads the pinned tree without switching branches. The checks write JSON reports and compile helpers, so run them in the disposable export. Keep the shell variables for subsequent sections.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch xingruic/cad https://github.com/Akshaj1234512/vera.git vera
cd vera
REPO="$PWD"
REV=886e589eb231b7827d946ae457252b06fde6f3aa
ROOT=$(mktemp -d)
export TMPDIR="$ROOT"
git archive "$REV" cad/hero-head/serviceable-head | tar -x -C "$ROOT"
HEADDIR="$ROOT/cad/hero-head/serviceable-head"
cd "$HEADDIR"
unzip -t 'Serviceable hero head.zip'
unzip -t 'Revised parts.zip'
unzip -q 'Serviceable hero head.zip' '*.step'
unzip -q 'Revised parts.zip'
unzip -p 'Serviceable hero head.zip' mechanisms.json | cmp - mechanisms.json
shasum -a 256 'Serviceable hero head.step'
find parts -name '*.step' | wc -l
```

Expect `cmp` to be silent, the unmodified STEP SHA-256 to be `8985a1ee43b39f2bb1083b8cff308165bcb44f008e0bf8bef31f43663adf4647` and 77 files under `parts/`. Stop on any failed command. Keep the spaces, underscores, signed screw numbers and upper/lower case in filenames. A regenerated STEP can have different metadata and entity order.

```sh
c++ --version
python3.13 -m venv "$ROOT/cad-env"
python3.14 -m venv "$ROOT/vtk-env"
CAD="$ROOT/cad-env/bin/python"
VTK="$ROOT/vtk-env/bin/python"
"$CAD" -m pip install build123d==0.13.0 cadquery-ocp-novtk==8.0.1.1.0 numpy==2.5.5 scipy==1.18.1
"$VTK" -m pip install numpy==2.5.5 scipy==1.18.1 vtk==9.6.2
```

The working environments used CPython 3.13.14 and 3.14.6 respectively, with Apple Clang 21. On macOS, install the Xcode command line tools if `c++` is missing. Use normal Python with assertions enabled. `python -O` disables important checks. A fresh `TMPDIR` keeps the compiled `stroke.cpp` and `grid.cpp` helpers and the routing grid separate from other builds.

## 2. Verify the release

Run these from `$HEADDIR`. Several scripts take minutes and may stay quiet while reading a large STEP. Stop on a traceback or failed assertion.

```sh
"$CAD" source/verify_export.py
"$CAD" source/confirm.py
"$CAD" source/sweeps.py
"$CAD" source/check_mount_motion.py
"$CAD" wiring/validate.py
"$VTK" wiring/hardware_check.py
```

| Check and output | What to look for |
| --- | --- |
| `verify_export.py` → `review/step-reimport.json` | 558 components, 37 groups and 77 changes, with `Body warnings {}`. It checks labels and group membership throughout, solid presence and validity on changed parts, and changed-part bounds against stored meshes within 0.3 mm. It calculates joint closure at 41 positions per facial drive and together from the JSON and `poses.py`. Maximum residual must be under 0.001 mm. |
| `confirm.py` → `review/boss-checks.json` | 26 tab seats. Gap below 0.01 mm, overlap below 0.001 mm³, positive withdrawal clearance at 1, 4, 10 and 15 mm. The smallest recorded sample was about 0.255 mm. |
| `sweeps.py` → `review/service-paths.json` | Empty `interference` for every motor. The triangle sweep tests case, screw and tool translations on the exposed carrier. Read `kept_parts` to see what was present. |
| `check_mount_motion.py` → `review/mount-contact.json` | Neutral plus 45 combinations. Inspect each contact. The release replay listed 99 contacts, all between parts moving rigidly together. A crossing between different motion groups fails the check. |
| `validate.py` → `wiring/checks.json` | Nine coupled states plus neutral and four mixed commands. Minimum modeled bundle clearance was 0.963 mm to hardware and 0.566 mm to another bundle. The self-case comparison excludes the first 2 mm at the outlet. |
| `hardware_check.py` → `wiring/hardware-check.json` | Review expected mating contacts. Card pull should report `{}` at 1 through 6 mm. Both driver paths encounter the corresponding rear upper guard and L2/R2 liner before removal. |

**What these checks establish.** Only the solid checks open the STEP directly. Motion and wiring checks use cached triangles, transforms and splines. Changing a STEP in a folder leaves those caches stale. A bounding-box check can miss an internal cut. Regenerate the affected meshes, verify the edited solids and repeat the tests after any design change. These results describe nominal geometry, with no allowance for fabrication variation, servo play, load deflection, wire fatigue or skin stiffness.

## 3. Reassemble the released geometry from Git alone

This is an optional reconstruction of the neutral assembly. It reads the shipped STEP for the 481 unchanged components and takes 32 replacements and 45 additions from `parts/`. The additions already have slots in the released hierarchy. Insert each once. This path is useful for understanding the hierarchy or recovering a group. It cannot recreate the original sculpt or the manufacturing history of a STEP body.

Run from `$HEADDIR` after section 1. The example writes only `Reassembled.step`. Use the original 77 files for the baseline comparison.

```sh
"$CAD" - <<'PY'
from pathlib import Path
import json
from build123d import Compound, export_step, import_step
def key(s):
    return s.replace(" ", "_")
spec = json.loads(Path("mechanisms.json").read_text())
delta = json.loads(Path("changes.json").read_text())
overrides = delta["replaced"] | delta["added"]
assert len(overrides) == 77
stock = import_step("Serviceable hero head.step")
index = {key(g.label): {key(p.label): p for p in g.children} for g in stock.children}
out = []
used = set()
for group, names in spec["groups"].items():
    children = []
    for name in names:
        body = index[key(group)][key(name)]
        if name in overrides:
            assert overrides[name] == group
            body = import_step(Path("parts") / (name + ".step"))
            assert body.is_valid and body.solids()
            used.add(name)
        body.label = name
        children.append(body)
    out.append(Compound(children=children, label=group))
assert used == set(overrides)
assert export_step(Compound(children=out, label="VERA serviceable facial mechanisms"),
                   "Reassembled.step")
PY
```

To verify without replacing the stock file, make a separate folder with the expected filename. Keep it isolated from any sibling `vera-full-servo-face`.

```sh
TEST=$(mktemp -d)
mkdir -p "$TEST/head/review"
cp -R source "$TEST/head/"
cp mechanisms.json changes.json "$TEST/head/"
cp review/assembly.npz "$TEST/head/review/"
cp Reassembled.step "$TEST/head/Serviceable hero head.step"
"$CAD" "$TEST/head/source/verify_export.py"
```

## 4. Rebuild the service revision from its predecessor

The original generator starts with the **513-component** `cad/vera-full-servo-face/`. For this historical method, use the archived copy with the hash below. For a fresh generation from the video, the source kit builds its own predecessor and runs its own service stage. The published `serviceable-head` directory does not include it. At minimum, preserve the following inputs.

- `Original shutter servo head.step` with SHA-256 `72763763e307ec20985c63b23b0f862897d7b89dd4b08f04cc08d18f0474c62d`, `mechanisms.json` and `review/assembly.npz` from the same revision.
- `parts/Blink L - fixed shutter journal.step` and the R counterpart, plus `parts/Pocketed Chassis_liner_L0.step` and `parts/Pocketed Chassis_liner_R0.step` **before** the brow feedthrough cuts.
- Keep `source/poses.py` and the predecessor's `parts/` and `interfaces/` for the wiring fallback and solid checks. The service folder needs its own `source/`, `wiring/`, `review/` and an empty `parts/`.

Use a second scratch export with the shell variables from section 1. Set `HISTORY` to the absolute path of the archived workspace containing `cad/` and `concept/`. The example uses a symlink only for reading the predecessor. All service outputs go in the new export.

```sh
HISTORY=/absolute/path/to/archived-workspace
BUILD=$(mktemp -d)
export TMPDIR="$BUILD"
git -C "$REPO" archive "$REV" cad/hero-head/serviceable-head | tar -x -C "$BUILD"
cd "$BUILD/cad/hero-head/serviceable-head"
test -f "$HISTORY/cad/vera-full-servo-face/Original shutter servo head.step"
ln -s "$HISTORY/cad/vera-full-servo-face" ../vera-full-servo-face
mkdir -p parts
mv review/assembly.npz "$BUILD/release.npz"
"$CAD" source/mounts.py
"$CAD" wiring/grommets.py
# For a new cable layout only, run paths.py then articulation.py here.
"$CAD" wiring/build.py
"$CAD" source/assemble.py
"$CAD" source/verify_export.py
```

**Why this order matters**

1. `source/datum.py` prefers the sibling predecessor when it finds its manifest. Without the predecessor, it falls back to the release for checking. `source/assemble.py` requires the actual earlier STEP and asserts 513 original names. Renaming the 558-component file cannot satisfy it.
2. `mounts.py` takes tab centers and axes from the motor definitions. `source/mounting-routes.json` sets the rib paths and `source/upper-routes.json` sets the reversed upper-lip supports. Boss radius, pilot radius, relief boxes, screw and journal cuts live in `mounts.py`. This produces 30 parts and `review/mounts.npz`. `grommets.py` bores two 4.08 mm passages and produces `wiring/replacements/` and `liners.npz`.
3. `wiring/geometry.py` prefers the service mesh if present. Moving the cached file aside lets it read the predecessor plus the new mounts and liners. To reproduce the release, retain `wiring/routes.json` and `wiring/flex.json`. To **redesign** routes, run `"$CAD" wiring/paths.py` then `"$CAD" wiring/articulation.py` before `build.py`. The first overwrites the optimized centerlines and includes hand-set brow controls. The second solves five configurations each for eye-pitch leads and the lower lip. Use a fresh temporary directory when inputs change.
4. `wiring/build.py` sweeps cable cross sections along cubic splines, reimports the solids and writes the schedule, manifest, parts and `cables.npz`. `assemble.py` substitutes 32 components, adds 45 and exports `groups/` for `Gaze yaw L`, `Gaze yaw R`, `Head chassis` and `Jaw`, then writes the complete STEP, group map, change list and updated meshes.
5. Repeat section 2 on an **isolated copy** of the results so the fallback reads the finished assembly. For example, `CHECK=$(mktemp -d)` then `cp -R "$PWD" "$CHECK/head"` and `cd "$CHECK/head"`. Use a fresh `TMPDIR`. Compare the reports to the pinned export. When dimensions change, review the actual affected surfaces and service paths as well.

The regenerated wiring manifest follows generation order. The published one is alphabetized. For a baseline comparison, compare group membership by name, retaining signs on screws. Check all motor and joint records separately. Never sort historical numbered skin parts in place. Older scripts use their indices as identities.

## 5. Historical authoring path from hero footage to the 513-component head

Use the kit recipe for a fresh build. This section documents upstream work in the **authoring archive**. It is a sequence of saved design studies, with manual fitting between stages. Work in an independent copy of the archive. Several scripts replace files on import or write into existing `parts/` folders. Do not run them against an archive shared by other builds.

### Reference and registration

The source was `~/Downloads/hero-concept.mp4`, 383 frames, SHA-256 `eccee04338cac48cbffae5d83519abde2013b7930441c0e2de21a1ac9b633a3d`. Obtain the original separately. `concept/hero-head/sculpt.py` supplies the starting frontal surface. The initial fit assumed bilateral symmetry and a 900 mm perspective distance. `surfaces.py` uses literal string replacements in the sculpt source, so preserve that source exactly when replaying the fit. Absolute scale, occluded surfaces and the rear closure were design choices.

For the historical programs add Shapely, Pillow and OpenCV to a copy of the CAD environment. Registration needs both OpenCV and Shapely because `fit.py` executes the beginning of `sculpt.py`. For studio work use a separate Python environment with Blender's `bpy`. Versions below reflect locally observed packages across environments.

```sh
"$CAD" -m pip install shapely==2.2.0 pillow==13.0.0 opencv-python==5.1.0.95
python3.13 -m venv "$ROOT/studio"
STUDIO="$ROOT/studio/bin/python"
"$STUDIO" -m pip install bpy==5.2.5 numpy==2.5.5 scipy==1.18.1 pillow==13.0.0
WORK=/absolute/path/to/disposable-authoring-copy
```

Run this read-only input check **before** creating or updating any registration files. It checks the original footage and lists the early source files needed to reach the first surface model. A missing item means the authoring copy is incomplete. Stop and restore it before proceeding.

```sh
"$CAD" - "$WORK" <<'PY'
from pathlib import Path
import hashlib, sys
import cv2

root = Path(sys.argv[1]).expanduser().resolve()
video = Path.home() / "Downloads/hero-concept.mp4"
expected = "eccee04338cac48cbffae5d83519abde2013b7930441c0e2de21a1ac9b633a3d"
with video.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise SystemExit("Different video. Check crops and landmark picks.")
cap = cv2.VideoCapture(str(video))
count = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    count += 1
cap.release()
if count != 383:
    raise SystemExit(f"Decoded {count} of 383 frames")
print("Original video verified. Decoded all 383 frames.")
src = root / "cad/vera-hero-img2cad/source"
scripts = ["observations", "fit", "views", "check_frame", "crown",
           "front_detail", "side_detail", "surfaces", "model"]
inputs = [root / "concept/hero-head/sculpt.py", *(src / (s + ".py") for s in scripts)]
missing = [p.relative_to(root) for p in inputs if not p.is_file()]
if missing:
    for p in missing:
        print("Missing", p)
    raise SystemExit("Stop before registration. Restore the authoring inputs.")
print("Listed source files present. Check the camera tool and later stages separately.")
PY
```

Once the input check passes, run registration in the disposable copy.

```sh
cd "$WORK/cad/vera-hero-img2cad" || exit 1
mkdir -p evidence parts
"$CAD" source/fit.py
"$CAD" source/views.py
"$CAD" source/check_frame.py
```

`source/observations.py` records four crops, hand-picked landmark pixels and exclusions for movable features. The main seed is frame 0 and the three smaller seeds use frame 95. `fit.py` estimates cameras and symmetric landmarks with robust least squares, then tracks the four performances separately. `views.py` selects distinct poses and refines `evidence/shape.npz`. It writes per-view crops and `camera.json`. `check_frame.py` prepares a separate main-frame-24 trace.

**Historical camera step.** The new kit uses its own solver and recomputes the camera frames. The original `img2cad camera` pass produced `evidence/<view>/fit/fit.json`, `frame.py` and `overlay.png`. Of 34 candidate views, the original review reported 30 accepted, plus the separate frame-24 check. A saved fit alone does not mean the view passed. The executable, its exact invocation and version are absent from the release. Use archived fits with their matching input crops or recover that tool and inspect reprojection overlays before continuing. After changing picks or footage, recompute the affected cameras. Do not pair old fits with new crops.

```sh
"$CAD" source/crown.py
"$CAD" source/surfaces.py
"$CAD" source/model.py
```

`crown.py` fits the dome against the traced `main_000` and `right_095` silhouettes. `surfaces.py` uses a thin-plate spline to deform the prior, with front and side traces in `front_detail.py` and `side_detail.py`. `model.py` interpolates cubic B-spline faces, trims their parameter-space boundaries, adds thickness and hardware, and exports the early neckless `VERA hero head.step` and numbered parts. With saved `source/grids.npz` and `source/panels.json`, running only `model.py` reproduces that early design stage.

### Later surface and mechanical stages

The design went through `vera-hero-orbital-revision`, `-surface-revision`, `-detail-fit`, `-crown-jaw`, `-temple-cheek`, `-neutral-fit`, `-temple-return`, `-upper-cheek`, `-eye-finish`, `-panel-definition` and `-seam-audit`, each with the `vera-hero` prefix. These stages depend on earlier grids, traces, camera fits, materials and numbered parts. Preserve the entire chain. The following entry points assume those inputs already exist.

```sh
cd "$WORK/cad"
S=vera-hero-seam-audit/source
"$CAD" "$S/build.py"
"$CAD" "$S/solid_check.py"
"$CAD" "$S/mesh_export.py"
"$CAD" "$S/edge_materials.py"
"$CAD" "$S/audit.py" "$PWD/vera-hero-seam-audit"
"$CAD" vera-mouth-jaw-prototype/source/build.py
"$CAD" vera-articulated-face/source/build.py
"$CAD" vera-articulated-face/source/package.py
"$CAD" vera-servo-frame-roll/source/build.py
"$CAD" vera-servo-frame-roll/source/assembly.py
```

- The seam builder replaces selected numbered solids. `junction.py` defines the three plate curves at each mouth corner, `port.py` cuts the hidden backing and `saddle.py` shapes the central forehead. The audit defaults to the previous panel study unless passed the explicit directory above. Inspect `evidence/material-orientation.json`, `step-check.json` and `evidence/vera-hero-seam-audit/stations.csv`. The accepted exterior had 295 solids.
- The jaw prototype contributes the magnet, shoe and plunger parts. `vera-articulated-face/source/design.py` defines the axes and limits. Its build and packaging scripts write `drives.json` and `Articulated face.step`. The roll study requires `vera-head-v5-full-motion/parts/` and `part_index.csv`. Only its neck and roll groups feed the serviceable original-shutter design. Keep the experimental moving-frame eyelids out of this assembly.
- `vera-full-servo-face` needs `vendor/HS-40.stp` and `vendor/HS-65HB.stp`, saved `source/placements.json`, `source/fitted-routes.json`, fitted `interfaces/` and both pocketed liner STEPs. Its `source/model.py` places the supplier geometry, separates the shaft, creates linkage solids and calls `assembly.py`. For a replay from existing fitted inputs, run the following from `$WORK/cad`.

```sh
cd "$WORK/cad/vera-full-servo-face"
"$CAD" source/model.py
"$CAD" source/verify.py
"$CAD" source/reimport.py
```

Check for 513 components, 37 groups, 13 stators and both shutters. Audit the generated group names before using it as section 4 stock. The earlier fitting iteration involved `relief.py`, `finish_liners.py`, `update_liners.py`, `interfaces.py` and `apply_interfaces.py`. Those depend on intermediate contact reports, selected paths and previously generated bodies. `quick.py` also references transient `/tmp/vera-face-first.json` and `.npz`. The Git checkout cannot reconstruct those design decisions. Prefer the frozen predecessor for a release replay.

## 6. Coordinate conventions and Fusion assembly

All STEP positions are in the **same head-local frame in millimetres**. The symmetry plane is YZ at X = 0. Positive Y points rearward, positive Z upward. For actuators, positive X is the head's L side. Some earlier panel labels and landmark picks use image-left. Inspect the actual coordinates before mirroring or attaching a drive. The early sculpt maps `(x, depth, z)` to `(x, −depth, z − 100)`. The released solids already include that change of origin.

Use [mechanisms.json](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/mechanisms.json) as the assembly map. `groups` lists the bodies moving together, `joints` gives parent, child, neutral center, axis and motion type, and `motors` describes the facial inputs. `source/poses.py` computes transforms from the requested **output** angles or strokes. For example, a 2.4 mm upper lip command is converted to a crank rotation using its rod length and crank radius. A slider's motor angle and travel are different quantities.

| Facial output | Range from neutral | What moves |
| --- | --- | --- |
| Eye yaw and pitch per side | ±15° and ±11° | Pitch rides on its yaw cradle. |
| Blink per side | 0–52° | A four-bar rotates the shutter behind stationary sculpted rims. |
| Brow per side | ±4° | The insert rotates around the registered brow axis. |
| Jaw | 0–18° | The servo and rod turn the jaw linkage. |
| Corner lift per side | 0–3 mm | A guided slider transmits motion through a magnetic shoe. |
| Upper and lower lip projection | 0–2.4 and 0–2.2 mm | The lower drive moves with the jaw. Measure its stroke relative to the jaw. |

The motor list covers 13 facial inputs. Neck yaw, pitch and roll have separate joints. The native setup sets roll to ±12°. The face test does not certify neck travel or torque.

### How the linked master was made

1. In the **VERA** hub, **VERA Robot Head** project, locate **Serviceable hero head → VERA - serviceable servo head**. Use the receipt to confirm the design. To experiment, create a distinct fit study. Copy any linked child you intend to change and point the study at the copy before editing. A copied parent can still reference shared children.
2. The service revision reused 33 existing references and revised four groups from **Original shutter full servo study**. The authoring archive records the removal and insertion plan in `review/native-plan.json` and group deltas in `review/* changes.step`. The Git release carries [changes.json](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/changes.json). If starting fresh, import the neutral STEP into a staging design, use the manifest to confirm the 37 top-level groups, then save each group as a separately referenced design. Within each group retain the named leaf components and fix their relative positions with a rigid group. Preserve the common origin. Insert each external group once at identity and ground **Neck base** only.
3. The historical Fusion helper is `cad/vera-full-servo-face/source/native.py` in the authoring workspace. It uses Fusion's embedded `adsk` API. After staging a **new**, linked assembly with all group names matching exactly, the setup call below shows the integration point. The original one-off cloud-copy wrapper is absent from Git. Never target the approved document or run a publishing script to inspect the baseline.

   ```python
   # Inside a Fusion script, with study_doc explicitly bound to the new assembly.
   from pathlib import Path
   import json, runpy
   d = Path("/absolute/path/to/disposable/cad/vera-serviceable-head")
   spec = json.loads((d / "mechanisms.json").read_text())
   setup = runpy.run_path(str(d.parent / "vera-full-servo-face/source/native.py"))["setup"]
   setup(d, document=study_doc, linked=True, spec=spec)
   ```

4. The helper places as-built revolute or slider joints in the listed child/parent order. It converts mm to Fusion API cm and angles to radians, aligns local Z to each joint axis, tests drive direction and sets limits. For manual setup use the same axes and centers. A `drive` entry identifies the controlling joint. Avoid independently driving a passive pin in the same linkage. On an existing joint the helper reuses the name, so an old pivot needs explicit inspection after a geometry edit.
5. Check isolated inputs at neutral, minimum, half positive travel, maximum and neutral again. Then command all positive endpoints together, measure each output relative to its parent and restore neutral. Compare [linked-joints.json](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/review/linked-joints.json) with the new readings. The script uses 0.035 for isolated error and 0.05 for simultaneous error, in degrees or millimetres as appropriate. Save the study, wait for sync, close and reopen the saved version. Verify all 37 external reference identities and versions, 558 leaf components, 46 joints, neutral positions, materials and camera orientation. STEP alone cannot recover native appearances, optical decals or joint history.

## 7. Review a revision before handing it off

**Visual checks.** For historical exterior review run the following in the copied authoring tree after `mesh_export.py` and `edge_materials.py`. Supply the original iris, studio reflection cards, light calibration, gaze files, per-view fits, `evidence/reveal-guides.json` and prior panel meshes. The comparison boards use macOS fonts and `cc -dynamiclib`. The renderer can overwrite a studio blend in the working copy.

To test the environment first, run `"$STUDIO" -c 'import bpy; print(bpy.app.version_string)'`. On this Mac, importing `bpy` inside the agent sandbox crashed before reading the model. Running from a normal host terminal worked. For a quick preview, set `VERA_VIEWS=main_000 VERA_SAMPLES=2` on the render command. Use the full view list and default sampling for comparison.

```sh
cd "$WORK/cad/vera-hero-seam-audit"
export VERA_VIEWS=right_351,main_000,right_095,right_171,left_380,check_main_024,right_222,right_156,middle_034,main_208
VERA_RENDER=final VERA_FACE_PLATES=0 "$STUDIO" source/render.py
VERA_RENDER=final VERA_FACE_PLATES=1 "$STUDIO" source/render.py
"$CAD" source/review.py
"$CAD" source/visual_audit.py
"$STUDIO" source/travel.py
```

These commands render the **seam-audit exterior**. For a new mechanical revision, reimport the actual delivered STEP or open the saved Fusion study and repeat the comparison with the same transforms. The historical renderer reads cached exterior arrays and expects old labels. Rebuild that mapping if the exterior changes. Distinguish calibrated studio images from native Fusion screenshots.

- Start with unlabeled, equal-scale thumbnails. Record the three strongest identity differences. Check near-front `right_351`, both turns `main_000` and `right_095`, high `right_171` and low `left_380`. Frame 24 was used in later feature fits. Reserve a genuinely unused view for any new fitting work. Record which views were used to tune the revision.
- Compare both sides of the crown, temple, ear, cheek, jaw and chin on the full assembly and plates alone. Check nose root and projection, eye opening, cheek and jaw widths at several levels. Inspect grazing highlights, brows, iris placement, lid edges, outer corners and all three plates at each mouth corner. Separate pose, light and reflections from geometry. Inspect seams for normal step, normal angle and in-plane gap individually.
- Exercise each shutter from 0° through 13°, 26°, 39° and 52° with yaw at −15°, 0°, +15° and pitch at −11°, 0°, +11°. Check lens, globe, trim and backing separately. At the original concentric pivot the sampled shutter gaps were roughly 0.29 mm to the lens and 0.34 mm to the fixed lid. Recheck small gaps on solids. Document the worst pose and any regressions after reimport.

**Assembly checks.** Follow the [service sequence](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/Service%20sequence.md) and [harness instructions](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/wiring/README.md). With the head supported and power disconnected, remove the crown, rear covers, upper guards and L2/R2 liners as needed. Release the terminal card screws and withdraw the card 6 mm rearward. Free the relevant leads and remove covers, links, horns and carriers required by `kept_parts`. The upper lip exits toward −X. Eye yaw lifts 16 mm and slides outboard after pitch removal. The jaw first moves 1 mm along +X, shifts 0.8 mm rearward, then continues along +X. Reverse the path to install, restore neutral, reconnect and check motion with the covers open.

Use the [lead schedule](https://github.com/Akshaj1234512/vera/blob/886e589eb231b7827d946ae457252b06fde6f3aa/cad/hero-head/serviceable-head/wiring/lead-schedule.json) to check connectors, actual lead length, the two brow feedthroughs and strain relief. Thread brow terminals before fitting plug housings. The neutral STEP leads are static. Hide them for native joint playback and inspect the flexible paths separately. Check the roughly 1.84 mm brow bend radius with real wire. The model stops at the terminal card. Upstream wiring, control electronics, loaded facial torque, thermal behavior, repeated cable motion, complete teardown and skin performance require hardware work. Do a physical fit trial before committing to a full build.

## Reproduction record

### Independent source-kit test

A fresh agent ran the recipe inside a macOS sandbox with a new Python environment, temporary home, the source kit and a verified copy of the clip. The launcher denied reads of the original workspace, host home, Autodesk application directories and other temporary workspaces, and blocked networking including the local Fusion endpoint. The agent had no inherited chat history. This was a process sandbox on the same machine, not a separate physical computer.

The replay succeeded **in stages**. The author supplied code corrections during the trial, including a seam-measurement prerequisite and the V5 origin handling. The agent reran the neck, then rebuilt the service layer from its own 513-component predecessor. A valid liner still intersected the yaw case by 54.14 mm³. Recutting the seat from the trial motor left a measured 0.493 mm gap. The first full harness check caught both brow cables touching the servo cases. Recomputing motor-local outlets and repacking from the same trial components cleared those contacts. No prebuilt VERA solids, release meshes or archived camera solutions entered the trial. The complete updated recipe has not yet had a second uninterrupted start-to-finish run.

The frozen neutral STEP was 212,819,498 bytes, SHA-256 `a4c537e9f8a1ce7afc4b2005ce80b66e252e2b9dc7b7fd8065c58820d03ef41f`. Its mechanism manifest was `5e2052729b5d9041379206b38d1789aa457f4e1c5da4972f8d465880b5efc892`. These identify this trial. A fresh STEP export may have different headers.

- The candidate matched the release on 558 named components, membership of all 37 motion groups, 46 joint definitions by name, linkage, type and limits, 13 facial inputs and three neck axes. The largest center change was 0.0188 mm and the largest axis change 0.156°, both at the brows.
- The 77 changed parts passed the service reimport check. Separate solid checks on 26 mounting seats found a minimum sampled withdrawal clearance of 0.255 mm on a blink rib. This is exposed-carrier access. The driver approaches to the rear terminal screws still require removal of the corresponding upper guards and liners.
- The facial closure test, 46 mount states, 14 harness states and six terminal withdrawal samples passed. Sampled minimum cable gaps were 0.963 mm to hardware and 0.565 mm between leads. No physical or native Fusion motion test was performed in this trial.


**How close was the rebuilt CAD?** The reviewer reimported the frozen STEP and the baseline independently. All 558 rebuilt components were valid. Solid counts and stored colors matched throughout. Fourteen parts differed in face count. The largest change in a bounding-box coordinate was 0.0790 mm at the left brow stator. The largest absolute volume change was 1.72 mm³ in the right pocketed liner. Recheck any feature references on edited faces before linking parts in Fusion.

Across 7,797,461 mesh samples in both directions, 95% were within 0.0071 mm of the opposing triangles and 99% within 0.049 mm. The largest sampled mesh gap was 0.404 mm on the right lower orbital joint. At that location the opposing STEP face was only 0.00172 mm away. Tessellation matters. These samples do not give a maximum error bound for continuous surfaces.

Under six shared camera poses, the neutral head silhouettes overlapped by 99.9964% or more after rounding. The largest difference was 19 pixels in the 1080-square image for `left_380`. The neck is excluded. The 99th percentile of the absolute depth difference reached 0.154 mm in `right_171`. The view `right_222` was held out of brow fitting only.

**How close was the CAD to the artist's head?** Against the two hand-traced fitting silhouettes, both exports scored 95.31% intersection over union on `main_000` and 95.25% on `right_095`. Residual differences remain around the ear, rear jaw and chin. The neutral CAD also has different gaze and eyelid states. Neither fitting frame supplies an independent measure of character accuracy.

**Mechanical exception.** The reproduced neck inherits the release's 32,000 mm³ overlap between the yaw and pitch case envelopes. In the separate origin study this pair has zero overlap. Other collisions, axis alignment, torque, wiring and assembly access in that study remain unverified. This finding concerns the STEP export. The team Fusion assembly was left untouched.

### First independent attempt with the original guide

A fresh agent tried [the guide at d831099](https://github.com/Akshaj1234512/vera/blob/d83109984144fe5145886789e93d24ac0e89c6fa/docs/cad-generation/README.md) with the original video and a fresh Python environment. The test process had a separate home and work directory. Access checks denied the prior project and Autodesk data, network connections and Fusion's local MCP endpoint. The release ZIPs, earlier geometry, cached fits and authoring scripts were excluded.

The video digest matched. All 383 frames decoded at 1600 × 900 and 24 fps. The first failing command was entering `cad/vera-hero-img2cad`. The directory was absent, and Python could not open `source/fit.py`. Registration never ran. **There was no candidate STEP to score for accuracy.** The successful tests below involving 34 selected views, 140 exterior parts and 558 assembly components used additional archived inputs.

As a separate image check, the agent extracted four seed crops with its own windows. On the main head in frame 0, row 300 spanned 589 pixels including the hardware at grayscale thresholds 220, 230 and 240. That single measurement cannot establish depth, scale or a visual match.

### Tests with the release and authoring archive

All six checks in section 2 passed on the pinned export. The resulting JSON data matched the archived reports, including the 26 tab seats, 13 exposed-carrier removal paths, 46 mounting states and 14 harness states. The mounting-seat check took several minutes on this Mac.

I checked this guide using disposable exports of `886e589` and existing local environments. Both ZIPs passed integrity checks. The neutral STEP matched the recorded digest. The four camera tracks each covered 383 frames. Replaying `fit.py`, `views.py` and `check_frame.py` reproduced the 34 selected view IDs and the archived fitted landmark coordinates. Some raw tracked angles wrap well beyond a full revolution. Use the filtered selections and check the overlays before trusting any pose.

With the two archived camera fits for `main_000` and `right_095`, the crown, surface and model scripts regenerated the early 140-part exterior. The saved grids matched numerically and the panel definitions matched byte for byte. The studio command rendered `main_000` at two samples using the later archived seam-audit meshes. This was an execution test of one camera.

The Git-only reassembly and the parameter rebuild using the archived predecessor and saved routes both passed `verify_export.py` with 558 components, 37 groups and 77 changed parts. The rebuild preserved motor and joint data, group membership and the lead schedule. Some tessellation bounds and ordering differed. The checks establish agreement on those quantities. They do not establish identical surfaces everywhere.

These archival checks used the existing Python installations. See the [independent source-kit test](#independent-source-kit-test) for the separate run with fresh dependencies. Neither exercise included fresh route optimization, native Fusion publication or physical fit tests.
