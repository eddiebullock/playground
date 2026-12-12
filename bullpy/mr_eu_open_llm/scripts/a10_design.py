"""
Design block of draft amendment A10, read from its one place: research/PREREG_A10_DRAFT.md.

Standard library only, so that any environment can hash it, as scripts/a9_design.py. Every A10
cell and output carries design_hash(). The block pins, by sha256, every frozen file A10 reuses
(A3's runner and statistics, A4's and A9's runners, analyses and inputs, the renderer, the
prompt, the scoring helpers and the generic runner), so a changed file stops every A10 runner.

Some values can only be set from records made on the cluster before the freeze: each panel
model's weight hash, environment and image-free input for V2, the classifier's weight hash and
the equivalence record. They are null in the draft. check_frozen() refuses while any is null or
while the draft pins no A10 code, so no A10 cell can be scored before the tag a10-freeze.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DRAFT = ROOT / "research" / "PREREG_A10_DRAFT.md"
# Restated in the draft. Any edit to the block must change both, on purpose.
DESIGN_SHA256 = "f44be614c22f59c9efaa8ec26dbe8839f2c5eb385ff82be33c4233c743a66e06"

_BLOCK = re.compile(r"^## Design block$.*?^```json\n(.*?)^```$", re.M | re.S)
_CODE = re.compile(r"^## Code hashes$.*?^```text\n(.*?)^```$", re.M | re.S)
_STATED = re.compile(r"Current `design_sha256` of the block below: `([0-9a-f]{64})`")

A10_FILES = (
    "scripts/a10_design.py",
    "scripts/a10_fetch.py",
    "scripts/a10_run.py",
    "scripts/a10_analyse.py",
    "slurm_jobs/a10_cpu.sh",
    "slurm_jobs/a10_gpu.sh",
    "slurm_jobs/a10_download.sh",
)


def block_bytes(path: Path = DRAFT) -> bytes:
    found = _BLOCK.search(path.read_text(encoding="utf-8"))
    if found is None:
        raise SystemExit(f"No design block in {path}.")
    return found.group(1).encode("utf-8")


def block_hash(path: Path = DRAFT) -> str:
    return hashlib.sha256(block_bytes(path)).hexdigest()


def stated_hash(path: Path = DRAFT) -> str:
    found = _STATED.search(path.read_text(encoding="utf-8"))
    if found is None:
        raise SystemExit(f"{path} states no current design_sha256.")
    return found.group(1)


def load_design(path: Path = DRAFT, expected: str = DESIGN_SHA256) -> Dict[str, Any]:
    actual, stated = block_hash(path), stated_hash(path)
    if actual != expected:
        raise SystemExit(f"A10 design block hash {actual} is not the pinned {expected}.")
    if actual != stated:
        raise SystemExit(f"A10 design block hash {actual} is not the {stated} that the draft states.")
    return json.loads(block_bytes(path))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


DESIGN = load_design()


def design_hash() -> str:
    """The block's hash. Carried by every A10 cell and output."""
    return DESIGN_SHA256


# --------------------------------------------------------------------------
# Pins and the freeze
# --------------------------------------------------------------------------


def check_pins(root: Path = ROOT, groups: Sequence[str] = ("a3", "a4", "a9", "shared"), *,
               local: bool = False) -> None:
    """Refuses any changed file that A10 reuses. local=True also checks the files kept off git."""
    wanted: Dict[str, str] = {}
    for group in groups:
        wanted.update(DESIGN["pins"][group])
    if local:
        wanted.update(DESIGN["local_pins"])
    for name, pinned in wanted.items():
        path = root / name
        if not path.exists():
            raise SystemExit(f"{name} is missing; A10 pins it at {pinned}.")
        digest = file_sha256(path)
        if digest != pinned:
            raise SystemExit(f"{name} is {digest}, not the pinned {pinned}.")


def code_pins(path: Path = DRAFT) -> Dict[str, str]:
    """A10's own code, pinned in the draft outside the block at the freeze. Empty before it."""
    found = _CODE.search(path.read_text(encoding="utf-8"))
    if found is None:
        return {}
    pins = {}
    for line in found.group(1).splitlines():
        if line.strip():
            name, digest = line.split()
            pins[name] = digest
    return pins


def check_code_pins(root: Path = ROOT, path: Path = DRAFT, *, require: bool = True) -> Dict[str, str]:
    pins = code_pins(path)
    if not pins and require:
        raise SystemExit(f"{path} pins no A10 code. A10 is not frozen.")
    for name, pinned in pins.items():
        digest = file_sha256(root / name)
        if digest != pinned:
            raise SystemExit(f"{name} is {digest}, not the pinned {pinned}.")
    return pins


def open_fields(design: Mapping[str, Any] = None) -> List[str]:
    """Values that only cluster records can set. Each must be filled before the freeze."""
    design = DESIGN if design is None else design
    missing = []
    for key, entry in design["panel"].items():
        for name in ("weights_sha256", "transformers", "torch", "environment", "v2_input"):
            if entry.get(name) is None:
                missing.append(f"panel.{key}.{name}")
        if entry.get("v2_input") not in (None, "strip_pixels", "grey"):
            missing.append(f"panel.{key}.v2_input (must be strip_pixels or grey)")
    if design["classifier"].get("weights_sha256") is None:
        missing.append("classifier.weights_sha256")
    if design["equivalence"].get("record_sha256") is None:
        missing.append("equivalence.record_sha256")
    return missing


def check_frozen(frozen_flag: bool, root: Path = ROOT, *, local: bool = True) -> str:
    """Everything that must hold before an A10 cell is scored. Returns the design hash."""
    if not frozen_flag:
        raise SystemExit("A10 is not frozen. No A10 cell may be scored until it is.")
    missing = open_fields()
    if missing:
        raise SystemExit("A10's block still has open fields: " + ", ".join(missing))
    check_code_pins(root, require=True)
    check_pins(root, local=local)
    record = root / DESIGN["equivalence"]["record"]
    if not record.exists() or file_sha256(record) != DESIGN["equivalence"]["record_sha256"]:
        raise SystemExit(f"{record} is missing or is not the pinned equivalence record.")
    return design_hash()


def own_code_sha256(root: Path = ROOT) -> Dict[str, str]:
    return {name: file_sha256(root / name) for name in A10_FILES if (root / name).exists()}


# --------------------------------------------------------------------------
# Constants from the block
# --------------------------------------------------------------------------
SEED: int = DESIGN["seed"]
PANEL: Dict[str, Dict[str, Any]] = DESIGN["panel"]
PANEL_MODELS: Tuple[str, ...] = tuple(PANEL)
LOCKED_MODELS = ("qwen3vl", "gemma4", "molmo2")
LABELS: Dict[str, str] = DESIGN["labels"]
OUTPUTS: Dict[str, str] = DESIGN["outputs"]
STAGE_A = DESIGN["stage_a"]
STAGE_B = DESIGN["stage_b"]
WORDINGS = DESIGN["wordings"]
PROTOTYPES = DESIGN["prototypes"]
CLASSIFIER = DESIGN["classifier"]
EQUIVALENCE = DESIGN["equivalence"]
CROSS_MODEL = DESIGN["cross_model"]
ALPHA: float = STAGE_A["alpha"]


def output_dir(part: str, root: Path = ROOT) -> Path:
    return root / OUTPUTS[part]


def a10_label(decision: str) -> str:
    """A4's rule outcome under A10's own name. A10's decisions are a class of their own."""
    return LABELS[decision]


# --------------------------------------------------------------------------
# A10.5: the two wordings
# --------------------------------------------------------------------------


def frozen_instruction(n_options: int) -> str:
    """The two instruction lines of scripts/prompts.build_4afc_prompt for the video_only condition."""
    first, second = WORDINGS["frozen_lines"]
    return first.format(n=n_options) + "\n" + second + "\n"


def worded(frozen_prompt: str, n_options: int, wording: str) -> str:
    """The frozen prompt with its two instruction lines replaced by one wording, and nothing else."""
    head = frozen_instruction(n_options)
    if not frozen_prompt.startswith(head):
        raise ValueError("The prompt does not start with the frozen instruction lines.")
    if wording not in ("W1", "W2"):
        raise ValueError(f"Unknown wording {wording}.")
    return WORDINGS[wording] + "\n" + frozen_prompt[len(head):]


# --------------------------------------------------------------------------
# A10.6: the prototype renders
# --------------------------------------------------------------------------


def prototype_config(label: str, au_cols: Sequence[str]) -> Dict[str, float]:
    """Every listed family on both sides at the block's amplitude, every other column absent (0)."""
    config: Dict[str, float] = {}
    for family in PROTOTYPES["aus"][label]:
        if family in PROTOTYPES["dropped_aus"]:
            continue
        columns = [c for c in au_cols if c[:4] == family]
        if not columns:
            raise ValueError(f"{family} has no column in the renderer's table; list it in dropped_aus.")
        for column in columns:
            config[column] = float(PROTOTYPES["amplitude"])
    return dict(sorted(config.items()))


def prototype_rows(au_cols: Sequence[str], stim_id_of) -> List[Dict[str, Any]]:
    """The A10.6 manifest: six prototypes and a neutral face on each of the eight identities.

    stim_id_of(identity, seed, config) is A4's stim_id, so a render's id is fixed by its pixels."""
    rows = []
    for identity, seed in PROTOTYPES["identities"]:
        gender = "M" if "male" in identity and "female" not in identity else "F"
        configs = [(label, prototype_config(label, au_cols)) for label in sorted(PROTOTYPES["aus"])]
        if PROTOTYPES["neutral"]:
            configs.append(("neutral", {}))
        for label, config in configs:
            rows.append({"stim_id": stim_id_of(identity, seed, config), "set": "prototype" if label != "neutral" else "neutral",
                         "prototype": label, "target": PROTOTYPES["label_of"].get(label, "None of the above"),
                         "identity": identity, "seed": int(seed), "gender": gender,
                         "au_json": json.dumps(config, sort_keys=True)})
    return rows


# --------------------------------------------------------------------------
# A10.7: the classifier's classes as the task's options
# --------------------------------------------------------------------------


def classifier_options(probabilities: Sequence[float], options: Sequence[str]) -> List[float]:
    """Class probabilities, in the block's class order, summed into the task's options."""
    classes = CLASSIFIER["classes"]
    if len(probabilities) != len(classes):
        raise ValueError(f"{len(probabilities)} probabilities for {len(classes)} classes")
    out = {o: 0.0 for o in options}
    for name, value in zip(classes, probabilities):
        out[CLASSIFIER["to_option"][name]] += float(value)
    return [out[o] for o in options]


def hard_choice(probabilities: Sequence[float], options: Sequence[str]) -> List[float]:
    """The sensitivity readout: all mass on the option of the top class (the first, if tied)."""
    classes = CLASSIFIER["classes"]
    top = max(range(len(classes)), key=lambda i: (probabilities[i], -i))
    return [1.0 if CLASSIFIER["to_option"][classes[top]] == o else 0.0 for o in options]
