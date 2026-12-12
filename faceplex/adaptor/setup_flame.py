"""Prepare the supplied official FLAME 2020 asset for the pinned UniLS decoder."""

import argparse
import hashlib
import inspect
from io import BytesIO
import os
from pathlib import Path
import runpy
import sys
import tarfile
from urllib.request import urlopen

import numpy as np


UNILS = "https://raw.githubusercontent.com/xg-chu/UniLS/9cad5969d6c05570d09222cdd0e7951d958243b1/"
DECA = "https://raw.githubusercontent.com/yfeng95/DECA/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2/"
CHUMPY = ("https://files.pythonhosted.org/packages/01/f7/865755c8bdb837841938de622e6c8b5cb6b1c933bde3bd3332f0cd4574f1/"
          "chumpy-0.70.tar.gz")


def fetch(url, limit):
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Download exceeded the size limit for {url}")
    return data


def setup(folder):
    folder = folder.resolve()
    source = folder / "generic_model.pkl"
    if not source.is_file():
        raise FileNotFoundError(f"Missing official FLAME 2020 asset at {source}")
    repo = folder / "unils"
    for name in ("core/libs/flame_model/FLAME.py", "core/libs/flame_model/lbs.py", "tools/convert_flame.py"):
        file = repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(fetch(UNILS + name, 100_000))
    (folder / "landmark_embedding.npy").write_bytes(fetch(DECA + "data/landmark_embedding.npy", 100_000))
    archive = fetch(CHUMPY, 1_000_000)
    if hashlib.sha256(archive).hexdigest() != "a0275c2018784ca1302875567dc81761f5fd469fab9f3ac0f3e7c39e9180350a":
        raise ValueError("Unexpected Chumpy source archive")
    legacy = folder / "legacy-python"
    with tarfile.open(fileobj=BytesIO(archive)) as tar:
        prefix = "chumpy-0.70/chumpy/"
        for member in tar.getmembers():
            if member.isfile() and member.name.startswith(prefix):
                target = (legacy / "chumpy" / member.name[len(prefix):]).resolve()
                if not target.is_relative_to(legacy.resolve()):
                    raise ValueError("Unexpected path in Chumpy archive")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(member).read())
    assets = repo / "assets"
    assets.mkdir(exist_ok=True)
    link = assets / source.name
    if not link.exists():
        link.symlink_to(source)
    # The upstream converter reads a trusted legacy asset using Chumpy. These
    # compatibility aliases live only for this one-time converter process.
    sys.path.insert(0, str(legacy))
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for name, value in dict(bool=bool, int=int, float=float, complex=complex, object=object, str=str, unicode=str).items():
        if name not in np.__dict__:
            setattr(np, name, value)
    os.chdir(repo / "tools")
    runpy.run_path("convert_flame.py", run_name="__main__")
    print(assets / "flame_2020.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="data-disk directory holding official generic_model.pkl")
    setup(parser.parse_args().folder)
