#!/usr/bin/env python3
"""The files A10 needs on the cluster, as `sha256sum -c` lines.

Prints one "<sha256>  <path>" line per file: every pin of A10's design block that a cluster run
reads (the tracked groups and the cluster-only files), A10's own code and the generic runner.
After copying the branch's files to the cluster's copy of the study, run `sha256sum -c` on this
list there: any line that fails stops the work until the reason is known (research/A10_RUNBOOK.md,
step 3). Files that only the Mac's analysis reads are left out.

    python research/scripts/a10_sync_list.py > a10_sync.sha256
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts import a10_design as a10  # noqa: E402


def wanted() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for group in ("a3", "a4", "a9", "shared"):
        out.update(a10.DESIGN["pins"][group])
    out.update(a10.DESIGN.get("cluster_pins") or a10.DESIGN.get("local_pins", {}))
    out.pop("data/external/snoek_au/au_emotion_data.zip", None)  # read only by the Mac's analysis
    for name in (*a10.A10_FILES, "research/PREREG_A10_DRAFT.md"):
        out[name] = a10.file_sha256(ROOT / name)
    return dict(sorted(out.items()))


def main() -> None:
    for name, digest in wanted().items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
