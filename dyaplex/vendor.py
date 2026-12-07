"""Pinned upstream code, imported in place (not copied).

third_party/ is git-ignored and recreated with ``python -m dyaplex fetch-upstream``.
"""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys

from speech_ai.model_assets import PERSONAPLEX_LM, PERSONAPLEX_RELEASE as PERSONAPLEX_CHECKPOINT, verify_asset

ROOT = Path(__file__).resolve().parents[1] / "third_party"
PINS = {
    # Last PersonaPlex code commit before the paper (arXiv v1, June 2026). HEAD (16419a2, Nov 2026)
    # changes context to 2048 and adds prompt pinning; the paper predates it.
    "personaplex": ("https://github.com/NVIDIA/personaplex.git", "3428dfd95309a7f3c84fd93259ded0f810d1ff91"),
    # Public GestureLSM RVQ-VAE (MIT). DyaPlex D.3: "only two changes to the public GestureLSM RVQ-VAE".
    "GestureLSM": ("https://github.com/andypinxinliu/GestureLSM.git", "f52ac2f53dd1b99beb74bbcdbdf1a98118a36a70"),
}
PERSONAPLEX_TOKENIZERS = {
    "tokenizer-e351c8d8-checkpoint125.safetensors": (384644900, "09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50"),
    "tokenizer_spm_32k_3.model": (552778, "78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d"),
}
KYUTAI_TOKENIZER_RELEASE = ("kyutai/moshiko-pytorch-bf16", "2bfc9ae6e89079a5cc7ed2a68436010d91a3d289")


def personaplex_lm_file():
    local = os.environ.get("VERA_PERSONAPLEX_WEIGHTS")
    name = "model.safetensors"
    repo, revision = PERSONAPLEX_CHECKPOINT
    if local:
        path = Path(local).expanduser()
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import LocalEntryNotFoundError

        try:
            path = Path(hf_hub_download(repo, name, revision=revision, local_files_only=True))
        except LocalEntryNotFoundError as error:
            raise FileNotFoundError(f"Missing local PersonaPlex {revision}/{name}. Stage it with "
                                    "scripts/acquire_vera_face.py personaplex --lm-only or set "
                                    "VERA_PERSONAPLEX_WEIGHTS to an authorized copy.") from error
    if path.suffix != ".safetensors":
        raise ValueError(f"{path}: the pinned PersonaPlex loader expects a .safetensors file")
    return path, {"repo": repo, "revision": revision, "files": {name: verify_asset(path, PERSONAPLEX_LM[name])}}


def personaplex_tokenizer_files(directory: Path | None = None, *, local_files_only: bool = False) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download
    from speech_ai.artifacts import file_digest

    if directory is None:
        configured = os.environ.get("VERA_PERSONAPLEX_TOKENIZER_DIR")
        if configured:
            directory = Path(configured).expanduser()
    repo, revision = PERSONAPLEX_CHECKPOINT
    result = {}
    for name, (size, digest) in PERSONAPLEX_TOKENIZERS.items():
        path = (directory / name if directory is not None else
                Path(hf_hub_download(repo, name, revision=revision, local_files_only=local_files_only)))
        if path.stat().st_size != size or file_digest(path) != digest:
            raise ValueError(f"{path}: tokenizer differs from the pinned PersonaPlex release")
        result[name] = path
    return result


def fetch_upstream() -> dict:
    ROOT.mkdir(exist_ok=True)
    result = {}
    for name, (url, commit) in PINS.items():
        target = ROOT / name
        if not target.exists():
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", url, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "-q", commit], check=True)
        result[name] = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                                      capture_output=True, text=True).stdout.strip()
    return result


def verify(names=PINS) -> dict:
    found = {}
    for name in names:
        _, commit = PINS[name]
        target = ROOT / name
        if not target.exists():
            raise RuntimeError(f"{target} is missing; run: python -m dyaplex fetch-upstream")
        head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        if head != commit:
            raise RuntimeError(f"{name} is at {head}, expected pinned {commit}")
        found[name] = head
    return found


def use_personaplex() -> None:
    path = str(ROOT / "personaplex" / "moshi")
    if path not in sys.path:
        sys.path.insert(0, path)


def use_gesturelsm() -> None:
    path = str(ROOT / "GestureLSM")
    if path not in sys.path:
        sys.path.insert(0, path)
