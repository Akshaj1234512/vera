#!/usr/bin/env bash
# Stage the pinned speech pipeline separately from the CAD checkout.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
rev=bd44a1e1a41f782c5dcdbcd928d31f01667555a6
model=$(realpath "${1:?Pass the directory containing Audio2Face-3D-v3.0 network.onnx}")
test -r "$model/network.onnx" || { echo "Missing network.onnx" >&2; exit 1; }
mkdir -p work/{tmp,cache}
export TMPDIR="$root/work/tmp" XDG_CACHE_HOME="$root/work/cache" UV_CACHE_DIR="$root/work/cache/uv"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=2
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
git cat-file -e "$rev^{commit}" 2>/dev/null || git fetch origin "$rev"
tool=nvidia-audio2face-audio2emotion
git -C .. archive "$rev" rig speech_ai "$tool/*.py" "$tool/requirements-linux-cpu.txt" \
    "$tool/results/retarget_compare.json" data/personaplex/assistant.wav | tar -xf - -C work
cd "work/$tool"
mkdir -p models
ln -sfn "$model" models/Audio2Face-3D-v3.0
if [[ ! -x ../cpu/bin/python ]]; then uv venv --python /usr/bin/python3 ../cpu; fi
uv pip install --python ../cpu/bin/python -r requirements-linux-cpu.txt
ffmpeg -v error -y -i ../data/personaplex/assistant.wav -t 6 -ar 16000 -ac 1 "$root/test.wav"
../cpu/bin/python run.py "$root/test.wav" --size 480 --out "$root/outputs"
