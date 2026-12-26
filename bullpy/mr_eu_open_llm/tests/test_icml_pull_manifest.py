"""The pull manifest: sha256 lists are parsed strictly and every pulled file must match."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/scripts"))

import icml_pull_manifest as pm  # noqa: E402


def test_parse_and_check(tmp_path):
    f = tmp_path / "results/x/cells/a.jsonl"
    f.parent.mkdir(parents=True)
    f.write_text("{}\n")
    digest = pm.sha256(f)
    sums = pm.parse_sums(f"{digest}  results/x/cells/a.jsonl\n")
    assert pm.check(sums, tmp_path) == {"results/x/cells/a.jsonl": {"sha256": digest, "cluster_sha256_matches": True}}
    with pytest.raises(SystemExit):
        pm.check([("0" * 64, "results/x/cells/a.jsonl")], tmp_path)
    with pytest.raises(SystemExit):
        pm.check([(digest, "results/x/cells/missing.jsonl")], tmp_path)
    with pytest.raises(SystemExit):
        pm.parse_sums(f"{digest}  /abs/path\n")
    with pytest.raises(SystemExit):
        pm.parse_sums(f"{digest}  ../up\n")
