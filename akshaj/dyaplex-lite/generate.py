"""Generate the ROBOT's own head/face trajectory for a conversation with DyaPlex-lite.

usage: generate.py AGENT_WAV PARTNER_WAV PARTNER_MOTION.npz OUT_TEACHER.npz [--temperature 0.9 --top-k 50 --seed 0]
  AGENT_WAV      what the robot says (e.g. PersonaPlex output)
  PARTNER_WAV    the human talking to the robot
  PARTNER_MOTION the human's 21 G channels (time_s, human, human_valid) at any frame rate
Writes a teacher file for gr-prepare (time_s, channels, human, human_valid, source) at 20 Hz.
Nothing from any recording of the robot's role is used: the motion is sampled.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import motion as M  # noqa: E402
import tokenizer as TK  # noqa: E402
from features import hubert_features  # noqa: E402

sys.path.insert(0, "/data/akshaj/vera-gr/rishabh")
from speech_ai.human import HUMAN_CHANNELS  # noqa: E402


def speech_track(model, path: Path, n: int) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav[:, 0]
    if sr != 16000:
        g = np.gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    h, t = hubert_features(model, wav)
    frame_t = (np.arange(n) + 0.5) * 0.05
    speech = np.stack([np.interp(frame_t, t, h[:, j]) for j in range(h.shape[1])], 1)
    hop = 800
    rms = np.array([np.sqrt(np.mean(wav[k * hop:(k + 1) * hop] ** 2) + 1e-10) if k * hop < len(wav) else 1e-5
                    for k in range(n)])
    return np.concatenate([speech, np.log(rms)[:, None]], 1).astype(np.float32)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent_wav", type=Path)
    ap.add_argument("partner_wav", type=Path)
    ap.add_argument("partner_motion", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    dur = min(sf.info(a.agent_wav).duration, sf.info(a.partner_wav).duration)
    n = int(dur * 20) // C.STRIDE * C.STRIDE
    from transformers import HubertModel
    hub = HubertModel.from_pretrained("facebook/hubert-base-ls960").cuda().eval()
    agent_sp = M.speech_steps(speech_track(hub, a.agent_wav, n))
    partner_sp = M.speech_steps(speech_track(hub, a.partner_wav, n))
    del hub

    pm = np.load(a.partner_motion)
    idx = np.clip(np.searchsorted(pm["time_s"], (np.arange(n) + 1) * 0.05) - 1, 0, len(pm["time_s"]) - 1)
    p_motion = pm["human"][idx].astype(np.float32)
    p_valid = pm["human_valid"][idx] > 0.5
    tok = TK.Tokenizer().cuda(); tok.load_state_dict(torch.load(C.ROOT / "tokenizer.pt")); tok.eval()
    p_codes = tok.encode(torch.from_numpy(p_motion[None]).cuda())[0]
    p_ok = torch.from_numpy(p_valid.reshape(-1, C.STRIDE).min(1)).cuda()

    model = M.MotionTower().cuda(); model.load_state_dict(torch.load(C.ROOT / "motion.pt")); model.eval()
    S = n // C.STRIDE
    a_sp, b_sp = torch.from_numpy(agent_sp).cuda(), torch.from_numpy(partner_sp).cuda()
    codes = torch.zeros(S, M.K, dtype=torch.long, device="cuda")
    ok = torch.ones(S, dtype=torch.bool, device="cuda")
    for s in range(S):
        lo = max(0, s + 1 - M.CTX)
        prev = torch.roll(codes[lo:s + 1], 1, 0)
        prev_ok = torch.roll(ok[lo:s + 1], 1, 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.context(prev[None], prev_ok[None], p_codes[lo:s + 1][None], p_ok[lo:s + 1][None],
                              a_sp[lo:s + 1][None], b_sp[lo:s + 1][None])[:, -1].float()
        codes[s] = model.sample_step(h, a.temperature, a.top_k)[0]
    motion = tok.decode(codes[None])[0].cpu().numpy().clip(-1, 1).astype(np.float32)
    np.savez_compressed(a.out, time_s=(np.arange(n) + 1) * 0.05 - 1e-6, channels=np.array(HUMAN_CHANNELS),
                        human=motion, human_valid=np.ones(n, np.float32),
                        source=np.array("dyaplex_lite_generated_robot_motion"))
    np.save(a.out.with_suffix(".codes.npy"), codes.cpu().numpy())
    print(f"wrote {a.out}: {n} frames ({n / 20:.0f} s); partner visible {p_ok.float().mean().item():.0%} of steps")


if __name__ == "__main__":
    main()
