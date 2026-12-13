"""Download only three inference files, verify checksums and install locally."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
REPO = "sneakybeaky/Qwen3-1.7B-Russian-NLI-Critic-GGUF"
REVISION = "990cb50544b3c1a5aaaddad1d966e3fb8d287495"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as file:
        for buf in iter(lambda: file.read(1048576), b""):
            sha.update(buf)
    return sha.hexdigest()


def main():
    from huggingface_hub import hf_hub_download

    for name, sha in json.loads((ROOT / "checksums.json").read_text()).items():
        target = ROOT / "weights" / name
        if not target.is_file() or digest(target) != sha:
            if "--verify-only" in sys.argv:
                raise RuntimeError(f"Missing file or checksum mismatch: {name}")
            path = Path(hf_hub_download(REPO, name, revision=REVISION, token=False))
            if digest(path) != sha:
                raise RuntimeError(f"SHA256 mismatch: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(".partial")
            shutil.copyfile(path, partial)
            partial.replace(target)
        print(f"OK  {name}")


if __name__ == "__main__":
    main()
