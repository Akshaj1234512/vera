"""CRC-check and extract the official VOCASET archives into a private workspace."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
from zipfile import ZipFile


ARCHIVES = ("audio", "sentencestext", "templates", "unposedcleaneddata")


def extract(input_dir, output):
    # Owner-only access applies to both the extracted dataset and all receipts.
    os.umask(0o077)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if output.is_symlink() or output.stat().st_uid != os.getuid() or output.stat().st_mode & 0o077:
        raise PermissionError(f"Expected a private user-owned output directory, got {output}")
    for name in ARCHIVES:
        source = input_dir/f"{name}.zip"
        final = output/name
        receipt = output/f"{name}.json"
        result_file = receipt.with_suffix(".partial")
        info = source.stat()
        signature = dict(archive=source.name, compressed_bytes=info.st_size, archive_mtime_ns=info.st_mtime_ns)
        if final.exists():
            if final.is_symlink() or not final.is_dir() or final.stat().st_mode & 0o077:
                raise PermissionError(f"Expected private extracted content under {final}")
            marker = receipt if receipt.is_file() else result_file
            if marker.is_file():
                result = json.loads(marker.read_text())
                if all(result.get(key) == value for key, value in signature.items()) and result.get("crc_verified"):
                    if marker == result_file:
                        result_file.rename(receipt)
                    print(f"{name}: existing CRC-verified extraction", flush=True)
                    continue
            raise FileExistsError(f"Move the existing {final} aside before re-extraction")
        staging = output/f".{name}.partial"
        staging.mkdir(exist_ok=True)
        if staging.is_symlink() or staging.stat().st_uid != os.getuid() or staging.stat().st_mode & 0o077:
            raise PermissionError(f"Expected private staged content under {staging}")
        with ZipFile(source) as archive:
            members = archive.infolist()
            entries = [PurePosixPath(member.filename) for member in members]
            if len(set(entries)) != len(entries) or any(
                entry.is_absolute() or ".." in entry.parts or "\\" in member.filename
                or stat.S_ISLNK(member.external_attr >> 16)
                for entry, member in zip(entries, members)
            ):
                raise ValueError(f"Unsafe or duplicate paths in {source}")
            files = 0
            for member, entry in zip(members, entries):
                target = staging.joinpath(*entry.parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                # Exhausting each ZipExtFile checks its CRC, including on retries.
                with archive.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                if target.stat().st_size != member.file_size:
                    raise ValueError(f"Incomplete ZIP member {member.filename}")
                files += 1
                if files % 20000 == 0:
                    print(f"{name}: {files:,} files verified and extracted", flush=True)
            signature.update(files=files, uncompressed_bytes=sum(m.file_size for m in members),
                             crc_verified=True)
        result_file.write_text(json.dumps(signature, indent=2)+"\n")
        staging.rename(final)
        result_file.rename(receipt)
        print(f"{name}: {files:,} files passed CRC and were extracted", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extract(args.input, args.output)
