# Source from the checkout root before the ORT CUDA workload.
vera_ort_site="$PWD/.venv-a2f-cuda/lib/python3.10/site-packages"
vera_ort_libs=$(find "$vera_ort_site/nvidia" -type d -name lib -printf '%p:' | sed 's/:$//')
export LD_LIBRARY_PATH="$vera_ort_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset vera_ort_site vera_ort_libs
