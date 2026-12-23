"""Build the anonymised code supplement for the ICML submission, and check it runs from a clean folder.

The supplement holds the toolkit (cuealign/), the frozen analysis code it loads, the locked derived
outputs its tests compare against, and those tests. It holds no stimuli, frames, renders or faces,
and no model outputs on clips or renders (those stay off git; see scripts/reproduce.py), so the
tests that need them skip.

Anonymity:
- Every file is scanned for identifying strings before the zip is written, and any hit stops the
  build.
- The strings are read at run time (the git user name and its parts, the remote account, the home
  folder, the login name), plus a fixed list of institution and service names.
- A file pinned by sha256 anywhere in the study is never edited.
- One comment line, in a file the toolkit does not pin, is replaced. The supplement's README
  says so and gives both hashes.

    python research/paper/icml2027/make_code_supplement.py [--out PATH]
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "build" / "code_supplement.zip"

FILES = [
    # toolkit
    "cuealign/__init__.py", "cuealign/_frozen.py", "cuealign/face_swap.py", "cuealign/diagnostic.py",
    "cuealign/cea.py", "cuealign/hf_runner.py", "cuealign/README.md",
    # frozen analysis code the toolkit loads, at its pinned bytes
    "research/scripts/analyse_rotation.py", "research/scripts/human_au_effects.py",
    "research/scripts/cfa_identifiability.py", "research/scripts/same_clip_cue_analysis.py",
    "scripts/__init__.py", "scripts/a4_analyse.py", "scripts/a4_design.py",
    # files A4's design hash covers, so they travel byte for byte
    "scripts/prompts.py", "scripts/run_stimulus_interventions.py", "research/scripts/render_au_faces.py",
    "research/reproduction/human_au_effects.json",
    # imported by the runner's scoring functions
    "scripts/stimulus_design.py", "scripts/stimulus_interventions.py", "scripts/vision_gates.py",
    "src/paper_v2/__init__.py", "src/paper_v2/option_score.py", "src/paper_v2/metrics.py",
    "src/paper_v2/schema.py",  # imported by analyse_rotation.py
    # locked derived outputs the tests compare against
    "research/reproduction/face_input_validity_summary.json", "research/reproduction/cfa_identifiability.json",
    "research/reproduction/eu_au_measures.csv", "results/a4/summary.json", "results/a9/summary.json",
    # exploratory analyses E1 to E7 and the compute account: scripts, the frozen code they load, outputs
    "research/scripts/icml_exploratory.py", "research/scripts/icml_exploratory_e6_e7.py",
    "research/scripts/icml_compute.py", "research/scripts/analyse_rotation_run.py",
    "scripts/face_input_validity.py", "scripts/analyse_stimulus_interventions.py",
    "research/reproduction/icml_e1_fixed_first.json", "research/reproduction/icml_e2_human_accuracy.json",
    "research/reproduction/icml_e3_answer_ceiling.json", "research/reproduction/icml_e4_answer_metrics.json",
    "research/reproduction/icml_e5_rotation_cea.json", "research/reproduction/icml_e6_frame_order.json",
    "research/reproduction/icml_e7_face_swap_sensitivity.json", "research/reproduction/icml_compute.json",
    # exploratory analyses E8 to E11, added after an internal review of a draft
    "research/scripts/icml_exploratory_e8_e11.py", "research/scripts/same_clip_family_analysis.py",
    "research/reproduction/icml_e8_bound_sensitivity.json", "research/reproduction/icml_e9_stage2_spectrum.json",
    "research/reproduction/icml_e10_stage2_residual.json", "research/reproduction/icml_e11_cea_anchors.json",
    # exploratory analyses E12 to E15, added after a second internal review of a draft
    "research/scripts/icml_exploratory_e12_e15.py",
    "research/reproduction/icml_e12_prototype.json", "research/reproduction/icml_e13_cross_group.json",
    "research/reproduction/icml_e14_observer_intervals.json", "research/reproduction/icml_e15_full_correction.json",
    # tests
    "tests/test_cuealign.py", "tests/test_cuealign_runner.py",
    "tests/test_icml_exploratory.py", "tests/test_icml_exploratory_e6_e7.py", "tests/test_icml_exploratory_e8_e11.py",
    "tests/test_icml_exploratory_e12_e15.py",
]

# Comment-only replacements, applied to the copy in the supplement and reported in its README.
REDACT = {
    "src/paper_v2/option_score.py": [("stays off the model stack until a CSD3 job is free.",
                                      "stays off the model stack until a cluster job is free.")],
}

INSTITUTION_TERMS = ("Cambridge", "CSD3", "cam.ac.uk", "/rds/", "hpc-work")

# Redacted reading copies of the preregistration and the decision log (NEEDS_INPUT 24, item 5, option (a);
# DECISIONS row 117). They go under preregistration/ and are never loaded by code. Their bytes differ from
# the frozen originals, so the README lists both hashes for each file.
PREREG_DIR = "preregistration"
PREREG_FILES = [
    "research/PREREGISTRATION.md",
    *[f"research/PREREG_A{n}_DRAFT.md" for n in range(2, 11)],
    "research/DECISIONS.md",
    "research/paper/v2/supplementary_table_decisions.md",
]
# Applied in order, before the author's own identifiers (identifiers()), which are replaced longest first.
PREREG_SUBS = [
    (r"git@[\w.-]+:[\w./-]+", "[repository]"),
    (r"(?i)\b[\w.-]*/playground(\.git)?\b", "[repository]"),
    (r"~?/?rds/project/[^\s`'\")\]]*", "[cluster storage]"),
    (r"~?/?rds/hpc-work[^\s`'\")\]]*", "[cluster storage]"),
    (r"\bhpc-work\b", "[cluster storage]"),
    (r"\brds-[A-Za-z0-9]{6,}\b", "[storage project]"),
    (r"(?i)\bbaron-cohen-sl3-(gpu|cpu)\b", "[account]"),
    (r"\bCSD3\b", "[cluster]"),
    (r"\bcam\.ac\.uk\b", "[institution domain]"),
    (r"\bCambridge\b", "[institution]"),
    (r"\bUIS\b", "[IT service]"),
    (r"\bSL[23]\b", "[service level]"),
    (r"(?i)\b(free|paid)[- ]tier\b", "[service level]"),
    (r"\bicelake(-himem)?\b|\bsapphire\b|\bcclake\b", "[CPU partition]"),
    (r"(?i)\bampere\b", "[GPU partition]"),
    (r"\b(dirac-)?gpu[12l]\b", "[GPU QoS]"),
    (r"\bintr\b", "[interactive QoS]"),
    # added after a full read of the redacted copies (2026-12-22): indirect pointers to the site,
    # the repository, other projects and venues, and one sentence on the dataset's creators
    (r"\bgpu-q-\d+\b", "[node]"),
    (r"\bmybalance\b", "[balance command]"),
    (r"Dec\d{4}-shutdown|`rebuilds`", "[reservation]"),
    (r"\b\d+ of (its )?74 (A100 )?nodes|\b74 (A100 )?nodes", "[N] nodes"),
    (r"\brds_(gb|files)\b", r"store_\1"),
    (r"\bRDS\b", "[cluster storage]"),
    (r"lab project store|group's RDS project( folder)?", "[cluster storage]"),
    (r"group's GPU account", "GPU account"),
    (r"(?i)\bbullpy/[\w./-]*|\bbullpy\b", "[repository]"),
    (r"\bMR_EU_(\w+)", r"PROJECT_\1"),
    (r"\bmr_eu_open_llm\b", "[project]"),
    (r"\bp1-pipeline\b", "[branch]"),
    (r"(?i)\bpublic (repo|repository|branch)\b", "repository"),
    (r"\bGitHub( Support)?\b|\bgithub\b", "[repository host]"),
    (r"\bCASCADE\b|\bCAS\b|\bcas_[\w*]*|\bhel-[\w*-]+", "[other project]"),
    (r"(?i)social world model( programme| runs)?", "[other project]"),
    (r"another project('s)?", "[other project]"),
    (r"Nature Human Behaviour", "[journal]"),
    (r"\bNeurIPS( 2027)?\b|\bTMLR\b", "[other venue]"),
    (r"Europe/London", "[time zone]"),
    (r"\bGMT\b", "UTC"),
    (r"(the team controls EU-Emotion and )?(EU-Emotion's |its )?creators are collaborators",
     "[the study's relationship to the dataset's creators is redacted for review]"),
]

README = """# Code supplement

Anonymised for review. It holds:

- `cuealign/`: the paper's three-stage protocol (Section 4) as a small package. Stage 1 is the face
  swap, Stage 2 the identifiability diagnostic of Section 3, and Stage 3 Cue Effect Alignment under
  randomised cues.
- The frozen analysis code the package loads. The package checks each file against its sha256
  before use, so an edited copy fails to load.
- The locked derived outputs the tests compare against, and the tests.
- The exploratory analyses E1 to E15 of the appendix and the compute account: their scripts, the
  frozen code they load, and their output files. Each output records the sha256 of its script and
  of every input. Rerunning them needs the model outputs, so their data tests skip here.

It holds no stimuli, frames, renders or faces, and no model outputs on clips or renders. Those
cannot be redistributed, so the tests that need them skip.

## Run

    python -m pytest -q tests

This needs Python 3.10 or later with numpy, scipy, pandas, scikit-learn, opencv-python and
pillow. The runner's tests also need torch and transformers.

## What runs here, and what was checked with the model outputs

{counts}

The locked decisions and the cue spectra are checked here. The tests that skip here were run on
the full data before submission. There they reproduce:

- the face-swap test on the three models of the single-face retest, exactly;
- the effect matrices and both alignment statistics in all eight cells of the main randomised-cue
  test;
- with `CUEALIGN_SLOW=1`, the frozen run's p values, intervals and reliabilities for one cell, to
  the bit. A second cell was checked the same way.

## Changes from the original files

{redactions}

## Preregistration (redacted reading copies)

`preregistration/` holds the preregistration, its amendments A2 to A10, the decision log and its
table, as reading copies. Each was redacted for review: names, the institution, the computing
service, its storage paths, account, service levels, partition and queue names, and repository links
became bracketed placeholders, and the result was read in full for anything else identifying. Nothing
else changed. Their freeze dates rest on the public repository's history, released with the paper.
No code reads these copies. Each line gives the file, the sha256 of the original, the sha256 here, and
the number of replacements.

{prereg}

Licence: MIT. The copyright line is withheld for review.
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def identifiers() -> list:
    found = set(INSTITUTION_TERMS)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    name, email = git("config", "user.name"), git("config", "user.email")
    if name:
        found.add(name)
        found.update(p for p in name.split() if len(p) >= 4)
    if email:
        # the local part only: a provider or noreply domain names no one
        local = email.split("@")[0]
        found.update({email, local})
        found.update(p for p in re.split(r"[+._-]+", local) if len(p) >= 4 and not p.isdigit())
    remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True).stdout
    # the last two parts of any remote form (https, git@host:, an ssh host alias): the account and the repository
    m = re.search(r"([^/:@\s]+)/([^/:\s]+?)(?:\.git)?\s*$", remote)
    if m:
        found.update(m.groups())
    # (2026-12-23) the project folder's own name, which the reading copies replace with [project]: a trial
    # build with A10's raw draft showed the scan above did not catch it
    found.add(ROOT.name)
    found.add(str(Path.home()))
    found.add(getpass.getuser())
    return sorted(found, key=str.lower)


def pinned_paths() -> set:
    """Every file whose sha256 the toolkit or A4's design hash depends on: never edited."""
    sys.path.insert(0, str(ROOT))
    from cuealign import _frozen
    from scripts import a4_design

    return set(_frozen.PINS) | set(a4_design.DESIGN_FILES)


def redact_prereg(text: str, ids: list) -> tuple:
    """A reading copy with every identifier replaced. Returns (text, number of replacements)."""
    count = 0
    for pattern, placeholder in PREREG_SUBS:  # paths and links first, so that no fragment of them is left
        text, n = re.subn(pattern, placeholder, text)
        count += n
    for term in sorted((i for i in ids if i not in INSTITUTION_TERMS), key=len, reverse=True):
        text, n = re.subn(re.escape(term), "[author]", text, flags=re.I)
        count += n
    return text, count


def build(out: Path) -> dict:
    ids = identifiers()
    pinned = pinned_paths()
    files, notes = {}, []
    for rel in FILES:
        data = (ROOT / rel).read_bytes()
        for old, new in REDACT.get(rel, []):
            if rel in pinned:
                raise SystemExit(f"{rel} is pinned; it cannot be edited")
            text = data.decode("utf-8")
            if text.count(old) != 1:
                raise SystemExit(f"{rel}: the text to replace is not there exactly once")
            before = sha256_bytes(data)
            data = text.replace(old, new).encode("utf-8")
            notes.append(f"- `{rel}`: in a comment, the name of a computing service became a generic word. The code "
                         f"is unchanged. sha256 {before} in the original, {sha256_bytes(data)} here.")
        files[rel] = data
    prereg = []
    for rel in PREREG_FILES:
        data = (ROOT / rel).read_bytes()
        text, n = redact_prereg(data.decode("utf-8"), ids)
        copy = text.encode("utf-8")
        files[f"{PREREG_DIR}/{rel}"] = copy
        prereg.append(f"- `{rel}`: {sha256_bytes(data)} original, {sha256_bytes(copy)} here, {n} replacements.")
    hits = []
    for rel, data in files.items():
        text = data.decode("utf-8", errors="ignore").lower()
        for term in ids:
            if term.lower() in text or term.lower() in rel.lower():
                hits.append((rel, f"identifier #{ids.index(term)}"))
    if hits:
        raise SystemExit(f"identifying strings found, nothing written: {hits}")
    return {"files": files, "notes": notes, "ids": ids, "prereg": prereg}


def write_zip(path: Path, files: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(files):
            info = zipfile.ZipInfo(f"code_supplement/{rel}", date_time=(2027, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, files[rel])


def check_clean(path: Path) -> str:
    """Unzip into a fresh folder and run the tests there, with no path from this tree."""
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(path) as zf:
            zf.extractall(tmp)
        folder = Path(tmp) / "code_supplement"
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "CUEALIGN_TINY_VLM", "CUEALIGN_SLOW")}
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                             cwd=folder, env=env, capture_output=True, text=True)
        tail = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else run.stderr[-500:]
        if run.returncode != 0:
            raise SystemExit(f"tests failed in the clean folder:\n{run.stdout[-3000:]}\n{run.stderr[-2000:]}")
        return tail


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    built = build(args.out)
    files = dict(built["files"])
    # first pass without the counts, to learn them; then the README carries them
    files["README.md"] = README.format(counts="(counted below)", redactions="\n".join(built["notes"]) or "None.", prereg="\n".join(built["prereg"])).encode()
    write_zip(args.out, files)
    counts = check_clean(args.out)
    files["README.md"] = README.format(counts=f"Here: {counts}.", redactions="\n".join(built["notes"]) or "None.", prereg="\n".join(built["prereg"])).encode()
    for term in built["ids"]:
        if term.lower() in files["README.md"].decode().lower():
            raise SystemExit("the README carries an identifying string")
    write_zip(args.out, files)
    check_clean(args.out)
    print(f"wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}: "
          f"{len(files)} files, {args.out.stat().st_size // 1024} KiB; clean-folder tests: {counts}")


if __name__ == "__main__":
    main()
