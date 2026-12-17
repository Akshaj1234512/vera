# open_teacher — open-weight teacher motion for the G/R pipeline

Drop-in replacements for the scripted stand-in teacher (`gr-teacher-script`),
writing the same teacher NPZ contract. Nothing in `speech_ai` is modified.

## Setup (Audio2Face-3D)

```sh
pip install huggingface_hub onnxruntime   # plus repo requirements.txt
hf download nvidia/Audio2Face-3D-v2.3.1-James --local-dir ../open-models/a2f3d-v2.3.1-james
```

Model license: NVIDIA Open Model License (commercial/non-commercial OK).
Weights are NOT in this repo — download them yourself (~160 MB).

## Usage

```python
from open_teacher.audio2face import write_teacher
write_teacher(Path("data/personaplex/assistant.wav"), None, True,
              Path("data/gr-v2/a2f/teacher.npz"),
              Path("../open-models/a2f3d-v2.3.1-james/network.onnx"))
```

Then `gr-prepare` / `gr-replay` exactly as with the scripted teacher.
Plumbing check without any model: `python -m open_teacher sine <wav> --stereo --out t.npz`

## Status / caveats

- Channels emitted: `jaw` (keypoint displacement) + `eye_yaw` (raw, ~radians).
  Other channels zero — neck is out of scope for this model by design (listening-side problem).
- Frame alignment assumes window-center timing; rest pose = median. Offline teacher only.
- Validate any file with `speech_ai.gr_data.load_teacher`; tests: `tests/test_open_teacher.py`.
