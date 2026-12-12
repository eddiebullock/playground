"""Load the study's analysis code, unchanged, with its bytes checked.

The toolkit adds no estimator of its own. Stage 1 calls the preregistered A1 functions and
Stage 3 the preregistered A4 functions, each frozen before the data it governs existed; Stage 2
calls the spectrum function behind the paper's Proposition 3 numbers. Every file is checked
against its sha256 at the a4-freeze tag (scripts/a4_analyse.py also against
research/reproduction/phase2_hash_check.json), so an edited copy fails to load.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src", ROOT / "research" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# sha256 of each file at the a4-freeze tag; the files in this tree are byte-identical to it.
PINS = {
    "research/scripts/analyse_rotation.py": "98890c5bff65f13abeb0549b61fe414dc9fa30082b84bcb564671683ec12e24f",
    "research/scripts/human_au_effects.py": "c02a945ba578156cc4394e7d3a49761ad6e74495585034fbb059a4ce40199a2b",
    "research/scripts/cfa_identifiability.py": "163a0a412693813373136f5adc8fbfff307faf12a49019bb26a154def1f7a5ad",
    "scripts/a4_analyse.py": "30f8f529d128b555ccfbf4d31ac3de70d91f90b1f5bfd52360ae9f39305fe56d",
    "scripts/a4_design.py": "a0bf7bb1c69ec7af1f11fabb5a9f31a6c694a30b92e624f1e1c241f161d062a8",
}
A4_DESIGN_PREFIX = "12c454da"  # A4 design_sha256, as in results/a4/summary.json


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(path: Path) -> None:
    """Raise unless the file at path is the pinned one."""
    path = Path(path).resolve()
    name = path.relative_to(ROOT).as_posix()
    digest = sha256(path)
    if PINS.get(name) != digest:
        raise RuntimeError(f"{name} sha256 {digest} is not the pinned {PINS.get(name)}")


def _by_path(name: str, rel: str):
    path = ROOT / rel
    check(path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def rotation():
    """research/scripts/analyse_rotation.py: actor sign-flip test, actor bootstrap, Holm (A1)."""
    return _by_path("analyse_rotation", "research/scripts/analyse_rotation.py")


@lru_cache(maxsize=None)
def a4():
    """scripts/a4_analyse.py and scripts/a4_design.py: CEA, its null, interval, reliability and rule."""
    from scripts import a4_analyse as an
    from scripts import a4_design as d

    for mod in (an, d, an.hae, sys.modules["analyse_rotation"]):
        check(Path(mod.__file__))
    digest = d.design_hash()
    if not digest.startswith(A4_DESIGN_PREFIX):
        raise RuntimeError(f"A4 design hash {digest[:8]} is not the frozen {A4_DESIGN_PREFIX}")
    return an, d


@lru_cache(maxsize=None)
def identifiability():
    """research/scripts/cfa_identifiability.py: the cue-spectrum diagnostic of Proposition 3."""
    return _by_path("cfa_identifiability", "research/scripts/cfa_identifiability.py")
