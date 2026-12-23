#!/usr/bin/env bash
# One-shot setup for the VERA head sim, run from anywhere (it cd's to the repo root):
#   1. .venv with uv (Python 3.11; uv downloads it if needed, no sudo)
#   2. uv pip install -e "sim[test]"
#   3. export the meshes from the CAD   -> sim/assets/serviceable/meshes/   (not in git)
#   4. rebuild the MJCF                 -> sim/faces/face_c_serviceable.xml (+ .tuning.json; in git, should not change)
#   5. pytest sim/tests
# Idempotent: safe to re-run. Needs uv on PATH (https://docs.astral.sh/uv/) and ffmpeg for the play.py tests.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

command -v uv >/dev/null || { echo "setup.sh: uv not found; install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }
command -v ffmpeg >/dev/null || echo "setup.sh: warning: ffmpeg not on PATH; play.py and its tests need it (they will be skipped)" >&2
[ -f cad/hero-head/serviceable-head/review/assembly.npz ] || { echo "setup.sh: run from a clone of the vera repo (cad/hero-head/serviceable-head missing)" >&2; exit 1; }

echo "== [1/5] venv (.venv, Python 3.11)"
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
    uv venv --python 3.11 .venv
fi
PY="$ROOT/.venv/bin/python"

echo "== [2/5] install sim[test]"
VIRTUAL_ENV="$ROOT/.venv" uv pip install --python "$PY" -e "sim[test]"

echo "== [3/5] export meshes"
"$PY" sim/tools/export_meshes.py

echo "== [4/5] build MJCF"
"$PY" sim/tools/build_mjcf.py

echo "== [5/5] tests"
"$PY" -m pytest sim/tests -q

echo "== done. Try: .venv/bin/python sim/tools/play.py <trajectory.npy> --fps 30  (see sim/README.md)"
