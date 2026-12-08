import struct, zlib
from pathlib import Path
import numpy as np


def read_skn(path):
    b = Path(path).read_bytes()
    nv, nt, nf, nb = struct.unpack_from("4i", b, 0); o = 16
    V = np.frombuffer(b, np.float32, 3 * nv, o).reshape(-1, 3).astype(float); o += 12 * nv
    UV = np.frombuffer(b, np.float32, 2 * nt, o).reshape(-1, 2).astype(float); o += 8 * nt
    F = np.frombuffer(b, np.int32, 3 * nf, o).reshape(-1, 3).copy()
    return V, UV, F


def read_png_alpha(path):
    b = Path(path).read_bytes(); o = 8; idat = b""
    while o < len(b):
        (ln,) = struct.unpack(">I", b[o:o + 4]); tag = b[o + 4:o + 8]; data = b[o + 8:o + 8 + ln]
        if tag == b"IHDR": w, h = struct.unpack(">II", data[:8])
        if tag == b"IDAT": idat += data
        o += 12 + ln
    raw = zlib.decompress(idat); stride = 4 * w; img = np.zeros((h, w, 4), np.uint8); prev = np.zeros(stride, np.int32)
    for i in range(h):
        ft = raw[i * (stride + 1)]; row = np.frombuffer(raw, np.uint8, stride, i * (stride + 1) + 1).astype(np.int32)
        if ft == 0: cur = row
        elif ft == 2: cur = (row + prev) & 255
        else:
            cur = np.zeros(stride, np.int32)
            for x in range(stride):
                a = cur[x - 4] if x >= 4 else 0; up = prev[x]; c = prev[x - 4] if x >= 4 else 0
                if ft == 1: cur[x] = (row[x] + a) & 255
                elif ft == 3: cur[x] = (row[x] + (a + up) // 2) & 255
                else:
                    p = a + up - c; pa, pb, pc = abs(p - a), abs(p - up), abs(p - c)
                    pr = a if (pa <= pb and pa <= pc) else (up if pb <= pc else c); cur[x] = (row[x] + pr) & 255
        img[i] = cur.reshape(w, 4); prev = cur
    return img[..., 3] / 255.0


