#!/usr/bin/env bash
# Test the real PortAudio route against a private PulseAudio server with two virtual devices.
set -euo pipefail
case ${1:-} in
  --personaplex-fixture) expected=4 ;;
  --dyaplex-fixture) expected=6 ;;
  *) expected=3 ;;
esac
if [[ $# != "$expected" ]]; then
  echo 'Usage: bash scripts/vera_portaudio_virtual.sh MODE PARTNER.wav NEW_OUTPUT_DIR [MODE_ARGUMENTS]' >&2
  echo 'Use OWN.wav, --speech-demo, --personaplex-fixture VOICE.wav, or --dyaplex-fixture PREPARED CODEC TOWER.' >&2
  exit 2
fi
source scripts/vera_face_env.sh
run="$3"
rate=16000
runner=.venv-a2f-cpu/bin/python
playback=playback.wav
if [[ $1 == --dyaplex-fixture ]]; then
  rate=24000
  runner=.venv-gpu/bin/python
  playback=duplex.wav
fi
mkdir "$run"
private=$(mktemp -d "$PWD/.cache/vera/pa.XXXXXX")
socket="$private/native"
export PULSE_SERVER="unix:$socket" PULSE_SOURCE=vera_partner.monitor PULSE_SINK=vera_out
export PULSE_STATE_PATH="$private/state"
server=
partner=
monitor=
case $1 in
  --speech-demo|--personaplex-fixture|--dyaplex-fixture) sync_delay= ;;
  *) sync_delay=${VERA_VIRTUAL_SYNC_PARTNER_DELAY_S:-} ;;
esac
cleanup() {
  if [[ -n $partner ]]; then kill "$partner" 2>/dev/null || true; wait "$partner" 2>/dev/null || true; fi
  if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi
  if [[ -n $server ]]; then pactl exit 2>/dev/null || kill "$server" 2>/dev/null || true; wait "$server" || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
dbus-run-session -- pulseaudio -n --daemonize=no --use-pid-file=no --exit-idle-time=-1 \
  --log-target="file:$PWD/$run/pulse.log" \
  -L "module-null-sink sink_name=vera_out rate=$rate channels=1" \
  -L "module-null-sink sink_name=vera_partner rate=$rate channels=1" \
  -L "module-native-protocol-unix socket=$socket auth-anonymous=1" &
server=$!
for _ in {1..30}; do
  [[ ! -S $socket ]] || break
  kill -0 "$server"
  sleep .1
done
pactl list short sinks > "$run/routing.txt"
pactl list short sources >> "$run/routing.txt"
parec --device=vera_out.monitor --raw --rate="$rate" --format=s16le --channels=1 --latency-msec=40 \
  > "$run/monitor.s16le" 2> "$run/monitor.log" &
monitor=$!
# Use a distinct application stream on the partner device. The robot output never feeds its input.
start_partner() {
  if [[ -n $sync_delay ]]; then
    local deadline=$((SECONDS + 20))
    until [[ -f "$run/device/audio-callback-ready.json" ]]; do
      if (( SECONDS >= deadline )); then
        echo 'Timed out waiting for the first audio callback'
        exit 1
      fi
      sleep .01
    done
    sleep "$sync_delay"
  fi
  exec paplay --device=vera_partner --latency-msec=40 "$1"
}
start_partner "$2" > "$run/partner.log" 2>&1 &
partner=$!
if [[ $1 == --speech-demo ]]; then
  device=(scripts/vera_device_speech_demo.py)
elif [[ $1 == --personaplex-fixture ]]; then
  device=(scripts/vera_personaplex_device.py --fixture --speech-device cpu --voice "$4"
    --device-label private-pulseaudio-virtual-loopback --cancel-at 4.45 --cancel-at 5.05)
elif [[ $1 == --dyaplex-fixture ]]; then
  device=(scripts/vera_dyaplex_native_fixture.py --portaudio --portaudio-seconds "${VERA_DYAPLEX_PORTAUDIO_SECONDS:-6.4}"
    --prepared "$4" --codec "$5" --tower "$6")
else
  device=(nvidia-audio2face-audio2emotion/device_duplex.py "$1"
    --input-device pulse --output-device pulse --device-label private-pulseaudio-virtual-loopback
    --input-latency .10 --output-latency .10 --partner-max-age .15 --hold "${VERA_VIRTUAL_HOLD:-1.30}"
    --threads "${VERA_VIRTUAL_ORT_THREADS:-4}" --experimental-right-pad-ms "${VERA_VIRTUAL_RIGHT_PAD_MS:-0}")
  if [[ ${VERA_VIRTUAL_BARGE_IN:-0} == 1 ]]; then
    device+=(--auto-barge-in)
  else
    device+=(--cancel-at 4.5 --cancel-at 5.1 --dialogue 7.2:happy,9.6:neutral)
  fi
  if [[ -n $sync_delay ]]; then
    device+=(--signal-first-callback)
  fi
  if [[ ${VERA_VIRTUAL_PREFETCH_NOISE:-0} == 1 ]]; then
    device+=(--warm-start --prefetch-noise)
  fi
  if [[ ${VERA_VIRTUAL_REUSE_SILENT_START:-0} == 1 ]]; then
    device+=(--reuse-silent-start)
  fi
  if [[ -n ${VERA_VIRTUAL_GAZE_CUES:-} ]]; then
    device+=(--gaze-cues "$VERA_VIRTUAL_GAZE_CUES")
  fi
fi
if [[ -n ${VERA_VIRTUAL_ECHO_CALIBRATION:-} && $1 != --speech-demo && $1 != --dyaplex-fixture ]]; then
  device+=(--echo-calibration "$VERA_VIRTUAL_ECHO_CALIBRATION")
fi
timeout --signal=TERM --kill-after=4s "${VERA_VIRTUAL_DEVICE_TIMEOUT:-90s}" "$runner" "${device[@]}" \
  --out "$run/device" > "$run/device.log" 2>&1
sleep .35
kill "$monitor"
wait "$monitor" || true
monitor=
.venv-a2f-cpu/bin/python - "$run" "$playback" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import correlate, correlation_lags
import soundfile as sf

root = Path(sys.argv[1])
monitor = np.fromfile(root / 'monitor.s16le', dtype='<i2').astype(float) / 32768
sent, sr = sf.read(root / 'device' / sys.argv[2], always_2d=True)
sent = sent[:, 0]
lag = int(correlation_lags(len(monitor), len(sent))[np.argmax(correlate(monitor, sent))])
left, right = max(0, -lag), min(len(sent), len(monitor) - lag)
a, b = sent[left:right], monitor[left + lag:right + lag]
report = {'coverage_samples': len(a), 'sent_samples': len(sent), 'monitor_samples': len(monitor),
          'capture_file_offset_s': lag / sr, 'correlation': float(np.corrcoef(a, b)[0, 1]),
          'matching_pcm_samples': int(np.count_nonzero(a == b)),
          'max_absolute_pcm_error_lsb': float((np.abs(a - b) * 32768).max(initial=0.0))}
(root / 'monitor-verification.json').write_text(json.dumps(report, indent=2) + '\n')
if len(a) < len(sent) or not np.isfinite(report['correlation']) or report['correlation'] < .98:
    raise SystemExit('The independent virtual output monitor did not verify the sent PCM')
PY
