"""Timestamped, local ingress for permitted partner FAU and jaw observations."""
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import socket
import time

import numpy as np
import torch

from speech_ai.human import SEAMLESS_AUS
from . import config as C
from .codec import FaceCodecEncoder
from .face_data import FAU, normalize_face_frames
from .layout import FACE, in_band

SCHEMA = 'vera-partner-fau-v1'
AU_END = 6 + len(SEAMLESS_AUS)
MAX_AGE_S = .15
MAX_PACKET_BYTES = 8192
QUEUE_DEPTH = 8


@dataclass(frozen=True)
class Observation:
    sequence: int
    source: float
    arrival: float
    frames: np.ndarray
    valid: np.ndarray


class LivePartnerFace:
    """Read one JSON observation per owner-only Unix datagram and encode it causally."""

    def __init__(self, path, codec, norm):
        if codec.cfg.nb_code != C.CODEBOOK_SIZE or codec.num_quantizers != FACE.codes:
            raise ValueError('Live partner input requires the face-v1 code bands')
        self.path, self.norm = Path(path), norm
        self.encoder = FaceCodecEncoder(codec)
        self.device = next(codec.parameters()).device
        self.socket = None
        self.source = {'mode': 'live_timestamped_partner_fau', 'schema': SCHEMA, 'representation': FAU,
                       'clock': 'same-host Python perf_counter seconds', 'max_age_s': MAX_AGE_S}
        self.reset()

    def reset(self):
        self.encoder.reset()
        self.pending = deque()
        self.seen_sequence = self.encoded_sequence = -1
        self.seen_source = -1.0
        self.stats = dict(received=0, invalid_packets=0, out_of_order=0, expired=0, queue_drops=0,
                          invalid_face_pairs=0, encoder_resets=0, encoded=0, cues=0, queue_high_water=0)

    def __enter__(self):
        if self.socket is not None:
            raise RuntimeError('Partner face socket is already active')
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        try:
            sock.setblocking(False)
            sock.bind(str(self.path))
        except BaseException:
            sock.close()
            raise
        self.socket = sock
        info = self.path.lstat()
        self.inode = (info.st_dev, info.st_ino)
        try:
            self.path.chmod(0o600)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        self.reset()
        return self

    def __exit__(self, *_):
        self.socket.close()
        self.socket = None
        try:
            info = self.path.lstat()
        except FileNotFoundError:
            return
        if (info.st_dev, info.st_ino) == self.inode:
            self.path.unlink()

    def _receive(self, data, arrival):
        self.stats['received'] += 1
        try:
            if len(data) > MAX_PACKET_BYTES:
                raise ValueError('Oversized face packet')
            msg = json.loads(data)
            sequence = msg['sequence']
            stamp = msg['capture_end_perf_s']
            valid = msg['valid']
            rows = np.asarray(msg['frames'], dtype=np.float32)
            if (msg['schema'] != SCHEMA or type(sequence) is not int or sequence < 0
                    or type(stamp) not in (float, int) or not 0 <= stamp <= arrival
                    or rows.shape != (2, self.encoder.codec.input_dim) or not np.isfinite(rows).all()
                    or np.any(np.abs(rows[:, 6:AU_END]) > 1) or np.any(rows[:, AU_END:])
                    or not isinstance(valid, list) or len(valid) != 2 or any(type(x) is not bool for x in valid)):
                raise ValueError('Invalid face packet')
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            self.stats['invalid_packets'] += 1
            return
        if sequence <= self.seen_sequence or stamp <= self.seen_source:
            self.stats['out_of_order'] += 1
            return
        self.seen_sequence, self.seen_source = sequence, stamp
        if len(self.pending) >= QUEUE_DEPTH:
            self.pending.popleft()
            self.stats['queue_drops'] += 1
        self.pending.append(Observation(sequence, stamp, arrival, rows, np.asarray(valid)))
        self.stats['queue_high_water'] = max(self.stats['queue_high_water'], len(self.pending))

    def poll(self, capture_s, origin):
        """Take the newest eligible observation for one completed audio capture block."""
        for _ in range(QUEUE_DEPTH):
            try:
                data = self.socket.recv(MAX_PACKET_BYTES + 1)
            except BlockingIOError:
                break
            self._receive(data, time.perf_counter())
        cue = {}
        while self.pending and self.pending[0].source - origin <= capture_s:
            item = self.pending.popleft()
            source = item.source - origin
            if source < max(0, capture_s - MAX_AGE_S):
                self.stats['expired'] += 1
                continue
            if self.encoded_sequence >= 0 and item.sequence != self.encoded_sequence + 1:
                self.encoder.reset()
                self.stats['encoder_resets'] += 1
            frames = normalize_face_frames(item.frames, item.valid, self.norm)
            codes = self.encoder.push(torch.as_tensor(frames[None], device=self.device))[0, 0].cpu().numpy()
            self.encoded_sequence = item.sequence
            self.stats['encoded'] += 1
            cue = {}  # a newer explicitly invalid pair cannot resurrect an older cue
            if not item.valid.all():
                self.stats['invalid_face_pairs'] += 1
                continue
            codes += C.PART_BAND['face']
            if not in_band(codes[None], FACE):
                raise RuntimeError('Live encoding returned invalid face-v1 codes')
            cue = {'partner_codes': codes, 'partner_source_s': source, 'partner_arrival_s': item.arrival - origin}
        self.stats['cues'] += bool(cue)
        return cue
