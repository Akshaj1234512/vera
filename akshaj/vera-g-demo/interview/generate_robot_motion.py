"""Generate the robot's OWN head/face motion for the interview with DyaPlex-lite.

Inputs (nothing from the real guest):
  robot_reply.wav     PersonaPlex's generated answers (the robot's voice)
  anchor_only.wav     the anchor's questions
  anchor_motion.npz   the anchor's face motion (valid only when she is on camera)
Output: robot_generated_motion.npz (time_s, channels, human, human_valid) on G's 20 Hz clock,
sampled autoregressively (temperature/top-k) from the motion tower.

usage: generate_robot_motion.py [--temperature 1.0] [--top-k 50] [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).parent
LITE = Path("/data/akshaj/dyaplex-lite")
sys.path.insert(0, str(LITE))
sys.path.insert(0, "/data/akshaj/vera-g-demo/a2f")
import common as C          # noqa: E402
import motion as M          # noqa: E402
import tokenizer as TK      # noqa: E402
from transformers import HubertModel  # noqa: E402
from features import hubert_features  # noqa: E402  (same HuBERT layer-9 + RMS recipe as training)

FPS = 20


def speech(model, wav_path, n):
    wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    wav = wav[:, 0]
    if sr != 16000:
        import scipy.signal as ss
        wav = ss.resample_poly(wav, 16000, sr).astype(np.float32)
    h, t = hubert_features(model, wav)
    ft = (np.arange(n) + 0.5) / FPS
    x = np.stack([np.interp(ft, t, h[:, j]) for j in range(h.shape[1])], 1)
    hop = 800
    rms = np.array([np.sqrt(np.mean(wav[k * hop:(k + 1) * hop] ** 2) + 1e-10) if k * hop < len(wav) else 1e-5
                    for k in range(n)])
    return np.concatenate([x, np.log(rms)[:, None]], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "robot_generated_motion.npz")
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    dur = sf.info(HERE / "robot_reply.wav").duration
    n = int(dur * FPS) // C.STRIDE * C.STRIDE
    S = n // C.STRIDE
    hub = HubertModel.from_pretrained("facebook/hubert-base-ls960").cuda().eval()
    agent_sp = M.speech_steps(speech(hub, HERE / "robot_reply.wav", n))
    partner_sp = M.speech_steps(speech(hub, HERE / "anchor_only.wav", n))
    del hub

    # anchor motion: 29.97/30 fps -> 20 Hz nearest frame
    am = np.load(HERE / "anchor_motion.npz")
    src_t = am["time_s"]
    idx = np.clip(np.searchsorted(src_t, (np.arange(n) + 0.5) / FPS), 0, len(src_t) - 1)
    p_motion, p_valid = am["human"][idx].astype(np.float32), am["human_valid"][idx]

    tok = TK.Tokenizer().cuda().eval()
    tok.load_state_dict(torch.load(LITE / "tokenizer.pt"))
    model = M.MotionTower().cuda().eval()
    model.load_state_dict(torch.load(LITE / "motion.pt"))
    with torch.no_grad():
        p_codes = tok.encode(torch.from_numpy(p_motion[None]).cuda())[0]
    p_ok = torch.from_numpy(p_valid.reshape(-1, C.STRIDE).min(1) > 0.5).cuda()
    asp = torch.from_numpy(agent_sp).cuda()
    psp = torch.from_numpy(partner_sp).cuda()

    codes = torch.zeros(S, TK.K, dtype=torch.long, device="cuda")
    ok = torch.ones(S, dtype=torch.bool, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(S):
            lo = max(0, s - M.CTX + 1)
            sl = slice(lo, s + 1)
            prev = torch.roll(codes[sl], 1, 0)[None]
            h = model.context(prev, ok[sl][None], p_codes[sl][None], p_ok[sl][None], asp[sl][None], psp[sl][None])
            codes[s] = model.sample_step(h[:, -1].float(), a.temperature, a.top_k)[0]
            if s % 500 == 0:
                print(f"step {s}/{S}", flush=True)
        motion = tok.decode(codes[None])[0].float().cpu().numpy()
    motion = np.clip(motion[:n], -1, 1).astype(np.float32)
    sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
    from speech_ai.human import HUMAN_CHANNELS
    np.savez_compressed(a.out, time_s=(np.arange(n) + 1) / FPS, channels=np.array(HUMAN_CHANNELS), human=motion,
                        human_valid=np.ones(n, np.float32),
                        source=np.array("dyaplex_lite_generated_from_robot_speech_and_anchor"))
    print("wrote", a.out, motion.shape, "std per channel", motion.std(0).round(2))


if __name__ == "__main__":
    main()
