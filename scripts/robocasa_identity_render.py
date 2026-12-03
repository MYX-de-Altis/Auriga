"""RoboCasa identity gate: the model-visible startup payload of one RoboCasa cell, rendered by any source tree and
compared with another render, with the payload an archived run actually sent, or with a tool catalogue.

``render`` runs the real Workbench start path of the tree on ``PYTHONPATH`` up to ``session.start`` (no simulator,
model, GPU or network) and records what Codex ``thread/start`` would carry, ``developerInstructions`` and
``dynamicTools`` (after the session's own presentation and the native namespace conversion), plus the registry
catalogue and the first actor turn (``turn/start``: the presented task text, model and effort). The complete
``thread/start`` parameters come from ``CodexSession.thread_start_parameters``, the method ``start`` sends, and
``capabilities_full`` is the text an actor ``robot_capabilities(detail='full')`` call returns at that point. The
script never inserts its own checkout, so it renders any revision with the same package layout: the condition file of
``--condition`` (``dev``: ``configs/robocasa-dev.json``, the default; ``official``: ``configs/robocasa-official.json``;
``report``: ``configs/robocasa-report.json``, the technical-report condition) or ``--config``, and the real RoboCasa
worker adapter, configured from the backend's own worker command line, on the
fixture kitchen of ``tests/robocasa_fixture.py`` (``tests`` must be on ``PYTHONPATH``; the official horizon resolves
from the pinned table). A condition with ``robocasa.trial_protocol='official_sequential'`` renders trial 0
(``run.trial_index`` 0) on the fixture's trial kitchen.

    PYTHONPATH=<tree>:<tree>/tests python scripts/robocasa_identity_render.py render --condition dev \\
        --ignore-local-config --out dev.json
    python scripts/robocasa_identity_render.py compare dev.json --render tests/fixtures/robocasa_dev_startup.json
    python scripts/robocasa_identity_render.py compare dev.json --codex-raw <run>/codex-raw.jsonl

The config is layered as the gateway layers it, including a machine-local ``configs/auriga.local.json`` of the
rendering tree; the result names it in ``local_config``, and ``--ignore-local-config`` renders without it.

``tests/fixtures/robocasa_dev_startup.json`` is the render of the fixture cell (OpenDrawer, seed 2) under the
development condition (the first command above): a change to any model-visible startup text must regenerate it
deliberately. The official condition renders the same payload byte for byte (its protocol settings add nothing the
actor reads), so it is compared with the same file. ``tests/fixtures/robocasa_report_startup.json`` is the same cell
under the technical-report condition (``--condition report``); its compared fields are byte for byte the render of the
v1-parity condition of revision 48f64ee (``--condition parity`` there), whose startup payload was checked against the
v1 package's own render of the same cell.

``compare`` reports every difference it finds (instructions by line, tools by name and field, the thread/start
parameters and the first turn) and exits 1 when any remains. An archived reference (``--codex-raw``, the run's
``codex-raw.jsonl``) was written with sorted object keys, so JSON values are compared without regard to key order;
list order (tool order, enums) still counts. Against another render the key order counts too. A cell differs from the
fixture in its task language, task and seed: pass ``--task``, ``--seed`` and ``--instruction`` from that run to render
the same cell. ``cell.map_window_steps`` records the retained world-map steps the rendered worker reports
(``capabilities.object_table.map_window_steps``).
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from copy import deepcopy
import difflib
import json
from pathlib import Path
import tempfile
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("prompt", "thread_settings", "developer_instructions", "dynamic_tools", "catalog", "thread_start",
          "first_turn", "capabilities_full")
# The condition files, by --condition.
CONDITIONS = {"dev": "configs/robocasa-dev.json", "official": "configs/robocasa-official.json",
              "report": "configs/robocasa-report.json"}
JSON_FIELDS = ("thread_start", "first_turn")
# A fixed label every render carries in its ``tree`` key, whichever tree rendered it; it is not one of the compared
# FIELDS and stays as it is, so the renders of older trees and the golden keep the same bytes.
TREE = "port"


class Reached(Exception):
    """Raised from the patched session.start once the payload is captured."""


def _load_config(Config, path, task, seed, root, ignore_local_config=False):
    """The run's Config as the gateway CLI builds it (defaults, the tree's configs/auriga.json and machine-local
    configs/auriga.local.json, the given file) with the cell's run fields and private paths as overrides; trial 0 under
    robocasa.trial_protocol='official_sequential'. Returns (config, the local config file that was layered or None)."""
    from auriga.core import config as module
    document = json.loads(Path(path).read_text())
    source = root / "config.json"
    source.write_text(json.dumps(document))
    run = dict(task=task, seed=seed, benchmark=True, run_dir=str(root / "run"))
    if (document.get("robocasa") or {}).get("trial_protocol") == "official_sequential":
        run["trial_index"] = 0
    overrides = {"run": run,
                 # Paths only: a private memory directory and Codex home per render.
                 "features": {"grasp_memory_dir": str(root / "memory")},
                 "model": {"codex_home": str(root / "codex-home")}}
    local = Path(module.LOCAL_CONFIG_PATH)
    layered = None if ignore_local_config or not local.exists() else str(local)
    patch = (mock.patch.object(module, "LOCAL_CONFIG_PATH", root / "no-local-config.json") if ignore_local_config
             else nullcontext())
    with patch:
        return Config.load(source, environ={}, overrides=overrides), layered


def render_payload(*, config=None, task="OpenDrawer", seed=2, instruction="Open the drawer.",
                   ignore_local_config=False, condition="dev"):
    """The startup payload of one cell rendered by the tree on PYTHONPATH (see the module docstring). ``condition``
    selects the condition file (CONDITIONS) unless ``config`` names one."""
    if condition not in CONDITIONS:
        raise SystemExit(f"render: unknown condition {condition!r} (choose {', '.join(CONDITIONS)})")
    from auriga.apps.gateway.workbench import Workbench
    from auriga.core.config import Config
    config_path = config or ROOT / CONDITIONS[condition]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config, local_config = _load_config(Config, config_path, task, seed, root, ignore_local_config)
        import robocasa_fixture
        # The fixture's kitchen values (V1_INPUTS in the fixture modules of older trees).
        fixture_inputs = getattr(robocasa_fixture, "FIXTURE_INPUTS", None) or robocasa_fixture.V1_INPUTS
        inputs = dict(fixture_inputs, task=task, seed=seed, task_language=instruction)
        kitchen = (robocasa_fixture.TrialFixtureKitchen(inputs)
                   if config.robocasa.trial_protocol == "official_sequential" else None)
        robot = robocasa_fixture.InProcessRobot(root / "robot", config, inputs, kitchen=kitchen, task=task, seed=seed)
        workbench = Workbench(root / "run", robot=robot, config=config)
        captured = {}

        def session_start(tools, instructions, *rest):
            captured.update(tools=deepcopy(tools), instructions=instructions)
            raise Reached()
        session = workbench.session
        session.start = session_start
        try:
            try:
                asyncio.run(workbench.start("", benchmark=True))
            except Reached:
                pass
            if "tools" not in captured:
                raise RuntimeError("render_did_not_reach_session_start")
            prompt = [item for item in workbench.store.records("configuration") if "prompt" in item][0]["prompt"]
            # The first turn carries the task prompt as the session presents it (run_turn).
            text = session.presentation.present_text(prompt)
            first_turn = dict(input=[dict(type="text", text=text)], model=session.model, effort=session.effort)
            thread_start = session.thread_start_parameters(captured["tools"], captured["instructions"])
            instructions, tools = thread_start["developerInstructions"], thread_start["dynamicTools"]
            # What an actor robot_capabilities(detail='full') read returns, through the actor presentation.
            harness = workbench.harness
            read = harness.actor_output.present(harness.invoke("robot_capabilities", {"detail": "full"},
                                                               {"tool_call_id": "render-capabilities"}, role="actor"))
            capabilities_full = session.presentation.present_text(read["contentItems"][0]["text"])
            map_window_steps = (json.loads(read["contentItems"][0]["text"]).get("object_table") or {}).get(
                "map_window_steps")
            payload = dict(prompt=text,
                           # thread/start model and config.model_reasoning_effort (the relay may alias the model).
                           thread_settings=dict(model=session.model, effort=session.effort),
                           developer_instructions=instructions, dynamic_tools=tools, catalog=captured["tools"],
                           first_turn=first_turn, thread_start=thread_start, capabilities_full=capabilities_full)
        finally:
            workbench.store.close()
            workbench.run_lock.close()
            robot.close()
        text = json.dumps(payload, sort_keys=False, ensure_ascii=False)
        payload = json.loads(text.replace(json.dumps(str(root))[1:-1], "<root>"))
    tree_root = Path(__import__("auriga").__file__).resolve().parents[1]
    config_path = Path(config_path).resolve()
    shown = (str(config_path.relative_to(tree_root)) if config_path.is_relative_to(tree_root) else str(config_path))
    return dict(tree=TREE, config=shown, local_config=local_config,
                cell=dict(task=task, seed=seed, instruction=instruction, map_window_steps=map_window_steps), **payload)


def render(arguments):
    result = render_payload(config=arguments.config, task=arguments.task, seed=arguments.seed,
                            instruction=arguments.instruction, ignore_local_config=arguments.ignore_local_config,
                            condition=arguments.condition)
    Path(arguments.out).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"rendered {result['tree']} payload -> {arguments.out}"
          + (f" (layered the local config {result['local_config']})" if result["local_config"] else ""))
    return 0


def _reference(thread_start, turn):
    """The comparable payload of one sent thread/start and first turn/start of an archived run: the run's own
    directory (the parent of ``cwd``) becomes ``<root>/run`` like a render's temporary root, and the per-run
    ``threadId`` is dropped."""
    payload = dict(developer_instructions=thread_start.get("developerInstructions"),
                   dynamic_tools=thread_start.get("dynamicTools"),
                   thread_settings=dict(model=thread_start.get("model"),
                                        effort=(thread_start.get("config") or {}).get("model_reasoning_effort")),
                   thread_start=dict(thread_start))
    if turn is not None:
        payload["prompt"] = "\n".join(item.get("text", "") for item in turn.get("input") or ()
                                      if item.get("type") == "text")
        payload["first_turn"] = {key: value for key, value in turn.items() if key != "threadId"}
    cwd = thread_start.get("cwd")
    if isinstance(cwd, str) and cwd:
        # cwd is <run_dir>/actor; a render's run directory is <root>/run.
        run_dir = str(Path(cwd).parent)
        payload = json.loads(json.dumps(payload).replace(json.dumps(run_dir)[1:-1], "<root>/run"))
    return payload


def archived_payload(path):
    """The first sent thread/start (developerInstructions, dynamicTools, model, effort and every other parameter)
    and the first sent turn/start of an archived codex-raw.jsonl."""
    start = turn = None
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        message = record.get("message") if isinstance(record, dict) else None
        if record.get("direction") != "sent" or not isinstance(message, dict):
            continue
        if message.get("method") == "thread/start" and start is None:
            start = message.get("params") or {}
        elif message.get("method") == "turn/start" and turn is None:
            turn = message.get("params") or {}
    if start is None:
        raise SystemExit(f"compare: no sent thread/start in {path}")
    return _reference(start, turn)


def _tool_differences(label, left, right, ordered=True):
    """Every per-tool difference between two lists of tool definitions (namespace wrappers expanded)."""
    def flatten(tools):
        rows = []
        for tool in tools or ():
            if tool.get("type") == "namespace":
                rows.append((f"namespace:{tool.get('name')}", {key: value for key, value in tool.items() if key != "tools"}))
                rows += [(f"{tool.get('name')}/{item.get('name')}", item) for item in tool.get("tools") or ()]
            else:
                rows.append((tool.get("name"), tool))
        return rows
    left_rows, right_rows = flatten(left), flatten(right)
    differences = []
    if [name for name, _ in left_rows] != [name for name, _ in right_rows]:
        differences.append(f"{label}: tool order/names differ:\n  left  {[name for name, _ in left_rows]}\n"
                           f"  right {[name for name, _ in right_rows]}")
    right_map = dict(right_rows)
    for name, tool in left_rows:
        other = right_map.get(name)
        if other is None:
            continue
        for key in sorted(set(tool) | set(other)):
            a = json.dumps(tool.get(key), ensure_ascii=False, sort_keys=not ordered)
            b = json.dumps(other.get(key), ensure_ascii=False, sort_keys=not ordered)
            if a != b:
                index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                differences.append(f"{label}: {name}.{key} differs at char {index}:\n  left  ...{a[max(0, index - 100):index + 100]}...\n"
                                   f"  right ...{b[max(0, index - 100):index + 100]}...")
    return differences


def _text_differences(label, left, right):
    if left == right:
        return []
    if left is None or right is None:
        return [f"{label}: present on one side only"]
    lines = list(difflib.unified_diff(right.splitlines(), left.splitlines(), "reference", "render", lineterm="", n=0))
    return [f"{label}: text differs\n" + "\n".join(lines)]


def _json_differences(label, left, right, ordered):
    """Differences of two JSON parameter objects, key by key (values compared with or without key order)."""
    if not isinstance(left, dict) or not isinstance(right, dict):
        return [] if left == right else [f"{label}: present on one side only"]
    found = []
    for key in sorted(set(left) | set(right)):
        a = json.dumps(left.get(key), ensure_ascii=False, sort_keys=not ordered)
        b = json.dumps(right.get(key), ensure_ascii=False, sort_keys=not ordered)
        if key not in left or key not in right:
            found.append(f"{label}: {key} present on one side only")
        elif a != b:
            index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            found.append(f"{label}: {key} differs at char {index}:\n  left  ...{a[max(0, index - 100):index + 100]}...\n"
                         f"  right ...{b[max(0, index - 100):index + 100]}...")
    return found


def differences(rendered, reference, *, ordered=True):
    """Every difference of a render from one reference, over the fields both carry. ``ordered=False`` compares JSON values without regard to object key order (archived references
    were written with sorted keys); list order always counts."""
    found = []
    for field in FIELDS:
        if field not in reference or (field in JSON_FIELDS and field not in rendered):
            continue
        if field in ("dynamic_tools", "catalog"):
            found += _tool_differences(field, rendered.get(field), reference.get(field), ordered)
        elif field in JSON_FIELDS:
            found += _json_differences(field, rendered.get(field), reference.get(field), ordered)
        elif field == "thread_settings":
            if rendered.get(field) != reference.get(field):
                found.append(f"{field}: render {rendered.get(field)} != reference {reference.get(field)}")
        else:
            found += _text_differences(field, rendered.get(field), reference.get(field))
    return found


def compare(arguments):
    rendered = json.loads(Path(arguments.render_file).read_text())
    references = []
    if arguments.render:
        references.append(("render " + arguments.render, json.loads(Path(arguments.render).read_text()), True))
    if arguments.codex_raw:
        references.append(("archived " + arguments.codex_raw, archived_payload(arguments.codex_raw), False))
    if arguments.catalog:
        references.append(("catalog " + arguments.catalog,
                           dict(catalog=json.loads(Path(arguments.catalog).read_text())), True))
    if not references:
        raise SystemExit("compare: give --render, --codex-raw and/or --catalog")
    total = 0
    for label, reference, ordered in references:
        found = differences(rendered, reference, ordered=ordered)
        print(f"== {label}: {len(found)} difference(s)" + ("" if found else ", identical fields: "
              + ", ".join(field for field in FIELDS if field in reference and field in rendered)))
        for difference in found:
            print(difference)
        total += len(found)
    return 1 if total else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    rendering = commands.add_parser("render", help="render the startup payload of one cell with the tree on PYTHONPATH")
    rendering.add_argument("--out", required=True)
    rendering.add_argument("--condition", choices=tuple(CONDITIONS), default="dev",
                           help="the condition file: dev (configs/robocasa-dev.json), official "
                                "(configs/robocasa-official.json) or report (configs/robocasa-report.json)")
    rendering.add_argument("--config", help="config file instead of the condition's")
    rendering.add_argument("--task", default="OpenDrawer")
    rendering.add_argument("--seed", type=int, default=2)
    rendering.add_argument("--instruction", default="Open the drawer.", help="the cell's native task language")
    rendering.add_argument("--ignore-local-config", action="store_true",
                           help="do not layer the tree's machine-local configs/auriga.local.json")
    comparing = commands.add_parser("compare", help="compare a render with references; exit 1 on any difference")
    comparing.add_argument("render_file")
    comparing.add_argument("--render", help="another render (e.g. of another revision)")
    comparing.add_argument("--codex-raw", help="codex-raw.jsonl of an archived run of the same cell")
    comparing.add_argument("--catalog", help="a tool catalogue (list of definitions)")
    arguments = parser.parse_args(argv)
    return render(arguments) if arguments.command == "render" else compare(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
