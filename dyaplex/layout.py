"""Dyadic token interleaving, positions and masks (§4.2-4.3, Eq. 1-4).

One frame = [A] a_1..a_K [B] b_1..b_K  (L_step = 2(K+1) = 46 tokens) [P Eq. 1].
Code slot order within a speaker: upper(6) hands(6) lower_trans(6) face(4); body codes are
slots 0-17 and face the last 4 [P Fig. 5 panel labels]; upper/hands/lower order [A from Fig. 2a].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C

SLOT_PART = np.array([C.PARTS.index(part) for part, _ in C.code_slots()])   # [K] part index per slot
BAND_LO = np.array([C.PART_BAND[p] for p in C.PARTS])
BAND_HI = BAND_LO + C.CODEBOOK_SIZE


@dataclass(frozen=True)
class TokenLayout:
    parts: tuple[str, ...]

    @property
    def codes(self):
        return sum(C.PART_QUANTIZERS[p] for p in self.parts)

    @property
    def step(self):
        return 2 * (self.codes + 1)

    @property
    def bands(self):
        return np.repeat([C.band_index(p) for p in self.parts], [C.PART_QUANTIZERS[p] for p in self.parts])


REFERENCE = TokenLayout(C.PARTS)
FACE = TokenLayout(("face",))
# Head posture + face: neck and head joints only (2 codes, no arms or torso) and the FAU/jaw codec (4 codes) per
# speaker. Same 12.5 Hz frames as face-v1, so speech caches are shared.
HEAD_FACE = TokenLayout(("head", "face"))
LAYOUTS = {"reference": REFERENCE, "face-v1": FACE, "head-face-v1": HEAD_FACE}


def frame_valid(spec, valid_body, valid_face):
    """Compact layouts train on frames where every coded part was observed."""
    return valid_face & valid_body if "head" in spec.parts else valid_face


def interleave(a_codes: np.ndarray, b_codes: np.ndarray, spec=REFERENCE) -> np.ndarray:
    """[F, K] global codes for A and B -> flat [F * 46] token ids."""
    if a_codes.shape != b_codes.shape or a_codes.ndim != 2 or a_codes.shape[1] != spec.codes:
        raise ValueError(f"Expected matched role matrices with {spec.codes} code columns")
    frames = len(a_codes)
    out = np.empty((frames, spec.step), dtype=np.int64)
    out[:, 0] = C.TAG_A
    out[:, 1:spec.codes + 1] = a_codes
    out[:, spec.codes + 1] = C.TAG_B
    out[:, spec.codes + 2:] = b_codes
    return out.reshape(-1)


def deinterleave(tokens: np.ndarray, spec=REFERENCE) -> tuple[np.ndarray, np.ndarray]:
    frames = len(tokens) // spec.step
    grid = tokens[: frames * spec.step].reshape(frames, spec.step)
    return grid[:, 1:spec.codes + 1].copy(), grid[:, spec.codes + 2:].copy()


def q_pos(length: int, start: int = 0, spec=REFERENCE) -> np.ndarray:
    """Frame index of every flat token [P Eq. 2]: floor(t / L_step)."""
    return (np.arange(start, start + length) // spec.step).astype(np.int64)


def token_role(length: int, start: int = 0, spec=REFERENCE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per flat position: speaker (0=A, 1=B), is_code, slot index (-1 for tags)."""
    within = np.arange(start, start + length) % spec.step
    speaker = (within >= spec.codes + 1).astype(np.int64)
    local = np.where(speaker == 0, within - 1, within - (spec.codes + 2))
    is_code = local >= 0
    return speaker, is_code, np.where(is_code, local, -1)


def targets(tokens: np.ndarray, supervise: str = "body", speakers: str = "AB", spec=REFERENCE):
    """Next-token labels over inputs tokens[:-1] -> tokens[1:] [P §4.3].

    Returns (labels, band) for each input position t: labels = tokens[t+1] where t+1 is a
    supervised code position, else -100; band = part index of the target slot (-1 if none).
    """
    length = len(tokens)
    speaker, is_code, slot = token_role(length, spec=spec)
    nxt_speaker, nxt_code, nxt_slot = speaker[1:], is_code[1:], slot[1:]
    allowed = np.isin(nxt_speaker, [ "AB".index(s) for s in speakers])
    supervised = nxt_code & allowed
    if supervise == "body":
        supervised &= spec.bands[np.maximum(nxt_slot, 0)] != C.PARTS.index("face")
    labels = np.where(supervised, tokens[1:], -100)
    band = np.where(nxt_code, spec.bands[np.maximum(nxt_slot, 0)], -1)
    return labels.astype(np.int64), band.astype(np.int64)


def va_labels(length: int, vad_a: np.ndarray, vad_b: np.ndarray, start_frame: int = 0, spec=REFERENCE) -> np.ndarray:
    """Speaking state at each code position t in V [P §4.3]: VAD of the speaker who owns the code
    at that frame [A]; -1 at tag positions."""
    speaker, is_code, _ = token_role(length, spec=spec)
    frame = q_pos(length, spec=spec) + start_frame
    lab = np.where(speaker == 0, vad_a[np.minimum(frame, len(vad_a) - 1)], vad_b[np.minimum(frame, len(vad_b) - 1)])
    return np.where(is_code, lab, -1).astype(np.int64)


def band_mask_for(band: int, vocab: int = C.VOCAB) -> np.ndarray:
    """Allowed logits for a target in part `band` [P §4.3 band mask]; tags never allowed."""
    mask = np.zeros(vocab, dtype=bool)
    mask[BAND_LO[band]:BAND_HI[band]] = True
    return mask


def in_band(codes: np.ndarray, spec=REFERENCE) -> bool:
    """codes [F, K] -> every slot inside its part band."""
    lo = BAND_LO[spec.bands][None, :]
    hi = BAND_HI[spec.bands][None, :]
    return bool(((codes >= lo) & (codes < hi)).all())


def window_frames(window_tokens: int, spec=REFERENCE) -> int:
    return window_tokens // spec.step
