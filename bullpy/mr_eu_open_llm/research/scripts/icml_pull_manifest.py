#!/usr/bin/env python
"""Record one pull of cluster outputs (cells and training records) into a git-ignored folder on the Mac.

The cluster's sha256 list (`sha256sum` run in the study folder there, paths relative to it) is compared with the
pulled copies; the manifest lists every file with its sha256 and whether it matched. A mismatch or a missing file
stops the run, and no manifest is written.

    python research/scripts/icml_pull_manifest.py --what "E26 cells" --sums sums.txt --jobs "42814871 to 42814889" \
        --out research/reproduction/icml_e26_pull_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sums(text: str) -> List[Tuple[str, str]]:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        digest, path = line.split(None, 1)
        path = path.lstrip("*").strip()
        if len(digest) != 64 or path.startswith("/") or ".." in Path(path).parts:
            raise SystemExit(f"not a relative sha256sum line: {line!r}")
        out.append((digest, path))
    return out


def check(sums: Sequence[Tuple[str, str]], root: Path = ROOT) -> Dict[str, Dict[str, object]]:
    files: Dict[str, Dict[str, object]] = {}
    for digest, rel in sums:
        local = root / rel
        if not local.exists():
            raise SystemExit(f"{rel} was not pulled")
        got = sha256(local)
        if got != digest:
            raise SystemExit(f"{rel}: sha256 {got[:12]} on the Mac, {digest[:12]} on the cluster")
        files[rel] = {"sha256": got, "cluster_sha256_matches": True}
    return files


def main(argv: Optional[Sequence[str]] = None) -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a.add_argument("--what", required=True)
    a.add_argument("--sums", required=True, type=Path, help="the cluster's sha256sum output, paths relative to the study folder")
    a.add_argument("--jobs", default="")
    a.add_argument("--out", required=True, type=Path)
    args = a.parse_args(argv)
    files = check(parse_sums(args.sums.read_text(encoding="utf-8")))
    record = {"what": args.what, "pulled_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "jobs": args.jobs,
              "n_files": len(files), "files": files}
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(args.out, len(files), "files checked")


if __name__ == "__main__":
    main()
