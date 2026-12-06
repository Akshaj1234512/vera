#!/usr/bin/env bash
# Play G (or baseline) motion on Kian's head in the VNC :57 viewer, looping.
# usage: view.sh [g|projected] [start_s] [duration_s]
set -euo pipefail
POL=${1:-g}; START=${2:-66}; DUR=${3:-40}
export DISPLAY=:57 XAUTHORITY=$HOME/.vnc/Xauthority57
VGL=/data/akshaj/tools/vgl
export LD_LIBRARY_PATH=$VGL/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cd /data/akshaj/vera-g-demo
exec $VGL/opt/VirtualGL/bin/vglrun -d egl /data/akshaj/vera/.venv/bin/python play_on_kian.py \
  "P1007-$POL/realized-motion.npz" --mode viewer --start "$START" --duration "$DUR" --loop \
  --label "$POL  P1007 ${START}s+"
