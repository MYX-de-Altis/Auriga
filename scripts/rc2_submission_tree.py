"""Export the trees an unsandboxed submission host runs (robocoliseum.submission_host_guard).

The host guard (``auriga/core/submission_host_guard.py``) refuses a launch unless the actor, which then runs with
this user's file access, can read nothing a compliant run does not need. This script writes the two trees it
accepts:

``--out``: the Auriga episode tree. ``git archive <rev>`` filtered by ``EXPORT_PATHS`` (the package, the
deployment files under ``third_party/robocoliseum``, the submission configs, the hosted launcher, the vendored
RoboProbe client the model proxy imports), without ``HARNESS_PRIVATE`` (development history, docs, tests,
results, benchmarks) and without the RoboDojo task recipes of that client (``submission_host_guard.task_recipe``:
``third_party/roboprobe/.../RoboDojo_Agent_L3_Inspect/recipes/*.md``; ``recipes/__init__.py`` stays). Every Python
source outside ``cortex/session/actor_source.published_files("robocoliseum")`` (the snapshot a sandboxed actor sees
unchanged) and ``VERBATIM_PATHS`` (digest-checked vendored code) loses its comments and docstrings, so development
notes do not travel; code, string literals and line numbers stay. ``SUBMISSION_TREE.json`` records the revision,
the removed paths (each left-out recipe by its path) and every file's sha256; the guard and the hosted agent check
and record it.

The model proxy of ``<rev>`` checks the vendored client against ``api-provenance.json``
(``apps/reference/reference_api.upstream``), which lists the recipes. Only a revision whose ``reference_api.py``
accepts the recipes this export leaves out (it calls ``removed_task_recipes``) is exported; an older revision
(such as 59e0cb8, the revision of evaluation 984582cd) is refused, since its episodes would fail at model-proxy start:
build such a revision's tree from a checkout of it, with its own copy of this script.

``--native-root GENIE --native-out DIR``: the policy-host Genie root (``export_native_root``): ``app/robot_cfg``,
``utils/IK-SDK`` and every preset yaml reduced to its ``task_name``/``sub_task_name`` lines (no step limits,
scoring or evaluation settings).

    python scripts/rc2_submission_tree.py --out /path/to/auriga-submission [--rev HEAD]
    python scripts/rc2_submission_tree.py --native-root ~/genie_sim_v36 --native-out /path/to/genie-policy-root
"""
from __future__ import annotations

import argparse
import ast
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tokenize

ROOT = Path(__file__).resolve().parents[1]
# Paths of the repository an episode tree carries (prefixes; HARNESS_PRIVATE is removed from them).
EXPORT_PATHS = ("auriga/", "third_party/robocoliseum/", "third_party/codex/", "configs/auriga.json",
                "configs/images.json", "configs/pricing/", "configs/robocoliseum-submission-s2.json",
                "configs/robocoliseum-submission-s2-profiles.json",
                "scripts/robocoliseum_hosted.sh", "pyproject.toml", "LICENSE", "requirements.lock.txt",
                "third_party/roboprobe/")
# Exported unchanged: the model proxy (cortex/session/model_proxy.py) imports the vendored RoboProbe client through
# apps/reference/reference_api.upstream, which checks every file's sha256 against api-provenance.json (all but the
# task recipes this export leaves out).
VERBATIM_PATHS = ("third_party/roboprobe/",)
# The module of the exported revision that checks the vendored client (see the module docstring).
REFERENCE_API = "auriga/apps/reference/reference_api.py"


def _guard():
    sys.path.insert(0, str(ROOT))
    from auriga.core import submission_host_guard
    from auriga.cortex.session.actor_source import published_files
    # The snapshot a sandboxed RoboColiseum actor sees: SOURCE_FILES plus the backend's actor_harness_source_files.
    return submission_host_guard, {"auriga/" + name for name in published_files("robocoliseum")}


def _private(name, private):
    path = PurePosixPath(name)
    return next((item for item in private if path == item or item in path.parents), None)


def _exported(name):
    return any(name == item or (item.endswith("/") and name.startswith(item)) for item in EXPORT_PATHS)


def accepts_removed_recipes(text):
    """Whether ``text``, a revision's ``REFERENCE_API``, accepts the task recipes an export leaves out: it calls
    ``submission_host_guard.removed_task_recipes``."""
    return any(isinstance(node, ast.Name) and node.id == "removed_task_recipes" for node in ast.walk(ast.parse(text)))


def strip_source(text):
    """``text`` without comments and docstrings; every other token, and every line number, unchanged.

    Comments become spaces, a docstring becomes ``""`` (``__doc__`` is then empty) followed by its line breaks."""
    lines = text.splitlines(keepends=True)
    edits = []  # (start (row, col), end (row, col), replacement)
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT and not (token.start[0] <= 2 and token.string.startswith("#!")):
            edits.append((token.start, token.end, ""))
    tree = ast.parse(text)

    def column(row, offset):  # ast offsets count UTF-8 bytes, tokenize and slicing count characters
        return len(lines[row - 1].encode()[:offset].decode(errors="ignore"))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                span = first.end_lineno - first.lineno
                edits.append(((first.lineno, column(first.lineno, first.col_offset)),
                              (first.end_lineno, column(first.end_lineno, first.end_col_offset)), '""' + "\n" * span))
    for (row, col), (end_row, end_col), new in sorted(edits, reverse=True):
        head, tail = lines[row - 1][:col], lines[end_row - 1][end_col:]
        if new.endswith("\n"):
            # Keep the line count: the replacement's line breaks stand for the removed ones.
            replacement = head + new.rstrip("\n") + tail
            lines[row - 1:end_row] = [replacement] + ["\n"] * (end_row - row)
        else:
            lines[row - 1:end_row] = [(head + new).rstrip() + ("\n" if tail.endswith("\n") else tail)]
    stripped = "".join(lines)
    ast.parse(stripped)  # still valid Python
    return stripped


def export(out, rev="HEAD", repo=ROOT):
    """Write the episode tree of ``rev`` into the empty or missing directory ``out``; returns the record."""
    guard, snapshot = _guard()
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", rev], check=True, capture_output=True,
                              text=True).stdout.strip()
    reference = subprocess.run(["git", "-C", str(repo), "show", f"{revision}:{REFERENCE_API}"], capture_output=True,
                               text=True)
    if reference.returncode != 0 or not accepts_removed_recipes(reference.stdout):
        raise SystemExit(f"{revision}: its {REFERENCE_API} checks every vendored RoboProbe file, so a tree without "
                         "the task recipes would fail at model-proxy start; export it from a checkout of that "
                         "revision with its own scripts/rc2_submission_tree.py")
    out.mkdir(parents=True, exist_ok=True)
    private = tuple(PurePosixPath(item) for item in guard.HARNESS_PRIVATE)
    removed, stripped = set(), []
    archive = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", revision], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=archive.stdout, mode="r|") as stream:
        for member in stream:
            if member.name == "pax_global_header" or member.type == tarfile.XGLTYPE or member.isdir():
                continue
            top = _private(member.name, private)
            if top is not None:
                removed.add(str(top))
                continue
            if not _exported(member.name):
                continue
            if guard.task_recipe(member.name):
                removed.add(member.name)
                continue
            if member.issym() or member.islnk() or not member.isfile():
                raise SystemExit(f"unexpected archive member {member.name}")
            data = stream.extractfile(member).read()
            if (member.name.endswith(".py") and member.name not in snapshot
                    and not member.name.startswith(VERBATIM_PATHS)):
                data = strip_source(data.decode()).encode()
                stripped.append(member.name)
            target = out / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o755 if member.mode & 0o111 else 0o644)
    archive.stdout.close()
    if archive.wait() != 0:
        raise SystemExit("git archive failed")
    record = guard.tree_record(out, source_revision=revision, removed=removed, stripped=stripped)
    (out / guard.TREE_RECORD).write_text(json.dumps(record, indent=1) + "\n")
    return {key: value for key, value in record.items() if key != "files"} | {"files": len(record["files"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="empty directory for the Auriga episode tree")
    parser.add_argument("--rev", default="HEAD")
    parser.add_argument("--native-root", help="Genie Sim checkout to reduce to a policy-host native root")
    parser.add_argument("--native-out", help="empty directory for that native root")
    args = parser.parse_args(argv)
    if not args.out and not args.native_out:
        parser.error("--out and/or --native-root with --native-out")
    if bool(args.native_root) != bool(args.native_out):
        parser.error("--native-root and --native-out go together")
    result = {}
    if args.out:
        result["tree"] = export(args.out, args.rev)
    if args.native_out:
        guard, _ = _guard()
        result["native_root"] = guard.export_native_root(args.native_root, args.native_out)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
