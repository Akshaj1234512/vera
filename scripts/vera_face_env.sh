# Source from the checkout root.
export CUDA_VISIBLE_DEVICES=""
export TMPDIR="$PWD/.cache/vera/tmp"
export XDG_CACHE_HOME="$PWD/.cache/vera/xdg"
export PIP_CACHE_DIR="$PWD/.cache/vera/pip"
export UV_CACHE_DIR="$PWD/.cache/vera/uv"
export HF_HOME="$PWD/.cache/vera/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$PWD/.cache/vera/torch"
export CUDA_CACHE_PATH="$PWD/.cache/vera/cuda"
# The pinned PersonaPlex helpers have an eager switch. This host's Torch 2.4.1
# reports no usable Triton backend even with its Triton wheel installed.
export NO_TORCH_COMPILE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$HF_HUB_CACHE" "$TORCH_HOME" "$CUDA_CACHE_PATH"
