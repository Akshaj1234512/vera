"""Fetch a bounded excerpt from the official public Multiface speech archives."""

import argparse
from http.client import HTTPSConnection
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


BASE = ("https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/"
        "MugsyDataRelease/v0.0/identities/6795937/")
UTTERANCE = "SEN_the_small_boy_put_the_worm_on_the_hook"
TRANSFER_LIMIT = 24_000_000


class Ranges:
    def __init__(self):
        self.transferred = 0
        url = urlsplit(BASE)
        self.conn = HTTPSConnection(url.netloc, timeout=18)
        self.prefix = url.path

    def get(self, archive, offset, count):
        if self.transferred + count > TRANSFER_LIMIT:
            raise ValueError("Multiface excerpt transfer would exceed its byte budget")
        byte_range = f"{offset}-{offset + count - 1}"
        self.conn.request("GET", self.prefix + archive, headers={"Range": f"bytes={byte_range}"})
        with self.conn.getresponse() as response:
            if response.status != 206 or not response.getheader("Content-Range", "").startswith(f"bytes {byte_range}/"):
                raise ValueError("Expected exact HTTP range from the public archive")
            data = response.read(count + 1)
        self.transferred += len(data)
        if len(data) != count:
            raise ValueError("Incomplete archive range")
        return data

    def members(self, archive):
        pos = 0
        while True:
            header = self.get(archive, pos, 512)
            if not header[0]:
                return
            name = header[:100].split(b"\0", 1)[0].decode()
            size = int(header[124:136].rstrip(b"\0 ").strip() or b"0", 8)
            yield Path(name).name, pos + 512, size
            pos += 512 + ((size + 511)//512)*512

    def member(self, archive, basename):
        for name, offset, size in self.members(archive):
            if name == basename:
                return self.get(archive, offset, size)
        raise ValueError(f"{basename} is absent from {archive}")


def fetch(out):
    out.mkdir(parents=True, exist_ok=True)
    remote = Ranges()
    metadata = remote.member("metadata.tar", "frame_list.txt").decode()
    ids = sorted({int(fields[1]) for line in metadata.splitlines() if len(fields := line.split()) == 2
                  and fields[0] == UTTERANCE})
    if not ids:
        raise ValueError("No official frame timestamps for this utterance")
    selected = set(ids)
    audio = out/"speech.wav"
    if not audio.exists():
        audio.write_bytes(remote.member("audio.tar", UTTERANCE + ".wav"))
    archive = "tracked_mesh--" + UTTERANCE + ".tar"
    found = set()
    topology = out/"topology.obj"
    for name, offset, size in remote.members(archive):
        if re.fullmatch(r"[0-9]{6}\.obj", name) and not topology.exists():
            # Connectivity is shared by all tracked meshes. Keep the archive
            # member ID so the corresponding binary and OBJ can be cross-checked.
            topology.write_bytes(remote.get(archive, offset, size))
            (out/"topology-frame.txt").write_text(Path(name).stem+"\n")
        if re.fullmatch(r"[0-9]{6}\.bin", name) and int(Path(name).stem) in selected:
            if size != 7306 * 3 * 4:
                raise ValueError(f"Unexpected Multiface mesh format for {name}")
            path = out/name
            if not path.exists() or path.stat().st_size != size:
                path.write_bytes(remote.get(archive, offset, size))
            found.add(int(Path(name).stem))
        if found == selected and topology.exists():
            break
    if found != selected or not topology.exists():
        raise ValueError(f"Missing registered meshes for frames {sorted(selected - found)}")
    report = dict(utterance=UTTERANCE, first_frame=ids[0], segment_frames=len(ids), excerpt=sorted(found),
                  capture_fps=30, downloaded_bytes_this_run=remote.transferred)
    (out/"source.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report | {"excerpt": len(found)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    fetch(parser.parse_args().out)
