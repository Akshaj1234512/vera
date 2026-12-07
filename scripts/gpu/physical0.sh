#!/usr/bin/env bash
# On jlian2, audit physical GPU 0 and launch a single explicitly masked workload.
set -euo pipefail
if [[ $(hostname -s) != jlian2 || $# == 0 ]]; then
    echo 'Usage on jlian2: bash scripts/gpu/physical0.sh command [args...]' >&2
    exit 2
fi
nvidia-smi -i 0 >&2
state=$(nvidia-smi -i 0 --query-gpu=uuid,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
IFS=, read -r uuid free_mib util temp <<< "$state"
[[ $uuid == GPU-* ]]
printf 'UTC %s GPU 0 %s free=%s MiB util=%s%% temp=%sC\n' "$(date -u +%FT%TZ)" "$uuid" "$free_mib" "$util" "$temp" >&2
if (( free_mib < ${VERA_GPU_REQUIRED_FREE_MIB:-21000} || util > 20 || temp >= 80 )); then
    echo 'GPU 0 headroom check failed' >&2
    exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
exec "$@"
