"""Season II identity gate: render the model-visible start payload of the evaluated configuration with any source
tree, so two trees can be compared field by field.

Renders come from two paths, both over ``configs/robocoliseum-submission-s2.json`` and
``configs/robocoliseum-submission-s2-profiles.json`` (``--configs``):

- ``hosted``: :func:`auriga.apps.robocoliseum_hosted.episode.render_config` of every served embodiment (unsandboxed
  check mode, ``--mujoco-timeout-s-per-row 2.5`` as in the evaluated launch); the hold-only robot launches no episode,
  so only its policy (rows and tasks of ``episode.hold_only_profiles``) is recorded;
- ``local``: the base file's sections with one profile merged over its ``robocoliseum`` section and the local
  estimation waiver (sandbox off, ``submission_allow_unsandboxed_actor``), as a local runner case uses them.

Every Season II task spelling renders under its own robot through the real Workbench start path against an in-memory
fake native request (the robot tests' fixtures: no simulator, model, GPU or network). Native Wuji runtimes render
through the Isaac Wuji fixture (``native_runtime='isaac'``, ``native_episode_rows=None``, every other key kept); their
runtime robot note is recorded on its own. Per render it records the task prompt, the developer instructions and tool
definitions sent to the session, the self-briefing task text, the full ``robot_capabilities`` and
``robot_information(section='all')`` replies, and the rendered ``features``/``model``/``robocoliseum`` sections with
the tree's defaults. Temporary roots, the tree root and the native root are scrubbed.

The tree under test is selected only by ``PYTHONPATH`` (the robot fixtures come from the tests directory on it); this
script never inserts its own checkout, so the same file renders any revision:

    PYTHONPATH=<tests>:<tree> python scripts/s2_identity_render.py --configs <tree>/configs --out <label>.json
    python scripts/s2_identity_render.py --compare base.json candidate.json      # exit 1 on the first difference
    python scripts/s2_identity_render.py --compare-all base.json candidate.json  # every differing (config, field)

Sections are compared on the key set both trees have; a key only one tree has must hold that tree's default.
``--overlay JSON`` merges a ``robocoliseum`` override object over every configuration before rendering.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
import tempfile
from unittest import mock

ROBOTS = ("g2op", "g1op", "arxone", "agilex")
CRSEMB = ("hang_cups_on_cup_tree", "keyboard_keycap_swap", "open_short_trash_can_and_throw_garbage",
          "pour_50ml_into_graduated_cylinder", "scrape_chicken_bone_into_bin", "write_uppercase_letter_with_pen")
FINEMANIP = ("insert_building_block", "insert_coin_into_money_box", "insert_ethernet_cable",
             "insert_straw_into_milk_tea_cup", "install_bearing_shaft_seat5mm", "phone_packaging",
             "plug_charging_cable_into_phone", "put_the_cap_on_the_pen_new")
WBC = ("deliver_tissues", "clean_the_blackboard", "match_and_pick_from_conveyor", "open_the_door",
       "open_the_roller_shutter", "pick_up_trash", "put_the_plates_on_the_shelf", "transport_cartons_to_table")
DEXMANIP = ("cover_cup_lid", "pick_up_a_package", "stack_bowls", "take_the_book", "take_the_scissors", "fold_cloth",
            "cloth_hanger", "drawstring_bag", "rubik_cube_solve")
# The 50 Season II tasks under two spellings each where Genie has two (g1op_/g1_ crsemb, g2crsb90dwbc_wbc_/
# g2crsb90d_wbc_ wbc), the wok task, the sending_food alias of deliver_tissues and one Season I control: 66 names.
TASKS = ([f"{robot}_crsemb_{skill}" for robot in ROBOTS for skill in CRSEMB]
         + [f"g2crsb90d_finemanip_{skill}" for skill in FINEMANIP]
         + [f"g2crsb90dwbc_wbc_{skill}" for skill in WBC]
         + [f"g2crsbwuji_dexmanip_{skill}" for skill in DEXMANIP]
         + ["g2op_manip_sorting_packages"])
TASKS += ([f"g1_crsemb_{skill}" for skill in CRSEMB] + [f"g2crsb90d_wbc_{skill}" for skill in WBC]
          + ["g2crsbwuji_dexmanip_wok_flip", "g2crsb90d_wbc_sending_food"])

BASE_FILE = "robocoliseum-submission-s2.json"
PROFILES_FILE = "robocoliseum-submission-s2-profiles.json"
# Embodiments the hosted agent serves with an Auriga episode, and the hold-only one (no episode).
HOSTED = ("g2_omnipicker", "g1_omnipicker", "arx", "agilex", "g2_crsb_90d", "g2_crsb_90d_wbc_chassis", "g2_crsb_wuji",
          "g2_crsb_wuji_libuipc", "g2_crsb_wuji_mujoco")
HOLD_ONLY = ("g2_crsb_wuji_newton",)
NATIVE_WUJI = ("g2_crsb_wuji_libuipc", "g2_crsb_wuji_newton", "g2_crsb_wuji_mujoco")
MUJOCO_TIMEOUT_S_PER_ROW = 2.5  # the evaluated launch's --mujoco-timeout-s-per-row
PORT = 47900
SECTIONS = ("features", "model", "robocoliseum")
FIELDS = ("prompt", "instructions", "tools", "briefing", "capabilities", "information", "note", "error")


def family_profile(task):
    """The profile (and hosted embodiment) of the robot a Season II task name belongs to."""
    for prefix, name in (("g1_crsemb_", "g1_omnipicker"), ("g1op_crsemb_", "g1_omnipicker"),
                         ("arxone_crsemb_", "arx"), ("agilex_crsemb_", "agilex"),
                         ("g2crsb90d_finemanip_", "g2_crsb_90d"), ("g2crsb90dwbc_wbc_", "g2_crsb_90d_wbc_chassis"),
                         ("g2crsb90d_wbc_", "g2_crsb_90d_wbc_chassis")):
        if task.startswith(prefix):
            return name
    if task.startswith("g2crsbwuji_dexmanip_"):
        skill = task[len("g2crsbwuji_dexmanip_"):]
        return {"fold_cloth": "g2_crsb_wuji_libuipc", "cloth_hanger": "g2_crsb_wuji_libuipc",
                "drawstring_bag": "g2_crsb_wuji_libuipc", "wok_flip": "g2_crsb_wuji_newton",
                "rubik_cube_solve": "g2_crsb_wuji_mujoco"}.get(skill, "g2_crsb_wuji")
    return "g2_omnipicker"


def robot_fixture(profile):
    """(request payload, stub kinematics, backend.robot_model_id) of a profile, from the robot tests' fixtures."""
    from test_robocoliseum_backend import Kinematics
    from test_robocoliseum_protocol import request
    if profile == "g2_omnipicker":
        return request(), Kinematics(), "G2_omnipicker"
    if profile in ("g2_crsb_90d", "g2_crsb_90d_wbc_chassis"):
        from test_robocoliseum_wbc import request_wbc
        return request_wbc(), Kinematics(), "G2_omnipicker"
    from auriga.robot.backends.robocoliseum.embodiments import spec
    if profile == "g1_omnipicker":
        from test_robocoliseum_emb_g1 import G1Kinematics, g1_request
        found = spec(profile)
        return g1_request(), G1Kinematics(found), found.robot_id
    if profile in ("arx", "agilex"):
        from test_robocoliseum_emb_arxagx import Stub6Kinematics, request12
        found = spec(profile)
        return request12(profile), Stub6Kinematics(found), found.robot_id
    from test_robocoliseum_emb_wuji import wuji_request
    return wuji_request(), Kinematics(), spec("g2_crsb_wuji").robot_id


def _merge(base, overlay):
    from auriga.core.config import _merge as merge
    return merge(base, overlay)


def local_sections(configs, profile, overlay=None):
    """features/model/robocoliseum of a local case: base sections, the profile over robocoliseum, the waiver."""
    base = json.loads((Path(configs) / BASE_FILE).read_text())
    profiles = json.loads((Path(configs) / PROFILES_FILE).read_text())["profiles"]
    rc = _merge(base["robocoliseum"], profiles[profile]["robocoliseum"])
    rc.update(overlay or {}, submission_allow_unsandboxed_actor=True)
    return {"features": dict(base["features"], sandbox_enabled=False), "model": deepcopy(base["model"]),
            "robocoliseum": rc}


def hosted_sections(configs, embodiment, task, root, native_root, overlay=None):
    """features/model/robocoliseum of the hosted episode config of ``embodiment`` (episode.render_config)."""
    from auriga.apps.robocoliseum_hosted import episode
    from auriga.apps.robocoliseum_hosted.embodiments import EMBODIMENTS
    base, profiles = Path(configs) / BASE_FILE, Path(configs) / PROFILES_FILE
    if overlay:
        # Overlay copies of both files; the base file's relative bindings are made absolute (they resolve against
        # its own directory).
        document = json.loads(base.read_text())
        rc = document["robocoliseum"]
        for key in ("ik_solver_config", "control_binding"):
            if isinstance(rc.get(key), str) and not Path(rc[key]).is_absolute():
                rc[key] = str((Path(configs) / rc[key]).resolve())
        rc.update(overlay)
        table = json.loads(profiles.read_text())
        for entry in table["profiles"].values():
            entry["robocoliseum"].update(overlay)
        base, profiles = root / BASE_FILE, root / PROFILES_FILE
        base.write_text(json.dumps(document))
        profiles.write_text(json.dumps(table))
    settings = episode.Settings(base_config=base, profiles=profiles, native_root=native_root,
                                runs_root=root / "runs", allow_unsandboxed_actor=True,
                                mujoco_timeout_s_per_row=MUJOCO_TIMEOUT_S_PER_ROW)
    session = root / "runs" / "session"
    session.mkdir(parents=True, exist_ok=True)
    config, record = episode.render_config(settings, embodiment, EMBODIMENTS[embodiment]["runtime"], task, session,
                                           PORT)
    return {name: config[name] for name in SECTIONS}


def render(task, profile, sections, root):
    """The recorded fields of one benchmark session start under ``sections`` with ``profile``'s robot fixture."""
    from auriga.apps.gateway.workbench import Workbench
    from auriga.core.config import Config
    from auriga.cortex.context import self_briefing
    from auriga.robot.backends.robocoliseum import RobotBackend
    from auriga.robot.backends.robocoliseum.protocol import Bridge

    class Reached(Exception):
        pass
    rc = dict(sections["robocoliseum"])
    note = None
    if rc.get("native_runtime", "isaac") != "isaac":
        from auriga.robot.backends.robocoliseum.embodiments.wuji import note as wuji_note
        note = wuji_note(Config.from_dict({"backend": {"environment": "robocoliseum"},
                                           **{name: sections[name] for name in SECTIONS}}).robocoliseum)
        rc.update(native_runtime="isaac", native_episode_rows=None)
    payload, kinematics, robot_model_id = robot_fixture("g2_crsb_wuji" if profile in NATIVE_WUJI else profile)
    config = Config.from_dict({"backend": {"environment": "robocoliseum", "robot_model_id": robot_model_id},
                               "run": {"task": task, "benchmark": True, "run_dir": str(root / "run")},
                               "features": dict(sections["features"], grasp_memory_dir=str(root / "memory")),
                               "model": sections["model"], "robocoliseum": rc})
    payload["params"]["prompt"] = "Complete the task."
    payload["params"]["segments"] = ["Pick up the object.", "Place it at the target."]  # public step texts
    bridge = Bridge()
    bridge.connect()
    backend = RobotBackend(config=config, run_dir=root / "robot", bridge=bridge, kinematics=kinematics)
    bridge.receive(payload)  # after the backend set the profile's ee_type and gripper wire
    try:
        workbench = Workbench(root / "run", robot=backend, config=config)
    except BaseException:
        backend.close()
        raise
    captured = {}

    def session_start(tools, instructions, *rest):
        captured.update(tools=tools, instructions=instructions)
        return "identity-gate-thread"

    def briefing(agent, store, observation, task_text, **kwargs):
        captured["briefing"] = task_text
        raise Reached()
    workbench.session.start = session_start

    def read(name, arguments):
        reply = workbench.harness.actor_output.present(workbench.harness.invoke(
            name, arguments, {"tool_call_id": "identity-" + name}, role="actor"))
        return "\n".join(item.get("text", "") for item in reply["contentItems"])
    try:
        with mock.patch.object(self_briefing, "generate", briefing):
            try:
                asyncio.run(workbench.start("", benchmark=True))
            except Reached:
                pass
        record = [item for item in workbench.store.records("configuration") if "prompt" in item][0]
        capabilities = read("robot_capabilities", {"detail": "full"})
        information = read("robot_information", {"section": "all"})
    finally:
        workbench.store.close()
        backend.close()
    return dict(prompt=record["prompt"], instructions=captured["instructions"],
                tools=json.loads(json.dumps(captured["tools"], sort_keys=True, default=repr)),
                briefing=captured.get("briefing"), capabilities=capabilities, information=information, note=note)


def section_record(sections):
    """The rendered sections and the tree's defaults of each of their keys (compare_sections)."""
    from auriga.core.config import Config
    defaults = Config().to_dict()
    return {name: {"value": deepcopy(sections[name]),
                   "defaults": {key: defaults.get(name, {}).get(key, "<no default>") for key in sections[name]}}
            for name in SECTIONS}


def render_all(configs, overlay=None):
    from auriga.apps.robocoliseum_hosted import episode
    from auriga.core.config import Config
    result = {"hosted": {}, "local": {}, "sections": {}, "hold_only": None}
    with tempfile.TemporaryDirectory() as directory:
        top = Path(directory)
        native_root = top / "native"
        native_root.mkdir()
        hold = episode.hold_only_profiles(Path(configs) / PROFILES_FILE)
        result["hold_only"] = {name: {"rows": value["rows"], "tasks": value["tasks"]} for name, value in hold.items()}
        for path in ("hosted", "local"):
            for profile in sorted(set(HOSTED) | set(HOLD_ONLY)):
                if path == "hosted" and profile in HOLD_ONLY:
                    continue
                key = f"{path}:{profile}"
                with tempfile.TemporaryDirectory(dir=top) as scratch:
                    try:
                        sections = (hosted_sections(configs, profile, "identity_gate_task", Path(scratch), native_root,
                                                    overlay)
                                    if path == "hosted" else local_sections(configs, profile, overlay))
                        Config.from_dict({"backend": {"environment": "robocoliseum"},
                                          **{name: sections[name] for name in SECTIONS}})
                        result["sections"][key] = section_record(sections)
                    except Exception as error:  # recorded, compared like any field
                        result["sections"][key] = {"error": f"{type(error).__name__}: {error}"}
                        continue
                for task in TASKS:
                    if family_profile(task) != profile:
                        continue
                    with tempfile.TemporaryDirectory(dir=top) as scratch:
                        try:
                            result[path].setdefault(profile, {})[task] = render(task, profile, sections, Path(scratch))
                        except Exception as error:
                            result[path].setdefault(profile, {})[task] = dict(error=f"{type(error).__name__}: {error}")
        text = json.dumps(result, sort_keys=True, indent=1, default=repr)
        import auriga
        tree = str(Path(auriga.__file__).resolve().parents[1])
        for root, label in ((str(native_root.resolve()), "<native>"), (str(native_root), "<native>"),
                            (str(top.resolve()), "<tmp>"), (str(top), "<tmp>"), (tree, "<tree>")):
            text = text.replace(root, label)
        text = re.sub(r"<tmp>/tmp[A-Za-z0-9_]+", "<scratch>", text)
    return json.loads(text)


def compare_sections(base, candidate):
    """Differing keys of one rendered section: common keys by value, one-sided keys against their tree's default."""
    if "error" in base or "error" in candidate:
        return ["error"] if base.get("error") != candidate.get("error") else []
    found = []
    for name in SECTIONS:
        left, right = base[name], candidate[name]
        for key in sorted(set(left["value"]) | set(right["value"])):
            if key in left["value"] and key in right["value"]:
                if left["value"][key] != right["value"][key]:
                    found.append(f"{name}.{key}")
            else:
                side = left if key in left["value"] else right
                if side["value"][key] != side["defaults"][key]:
                    found.append(f"{name}.{key}:one-sided-non-default")
    return found


def differences(first, second):
    """[(config, field)] of every difference between two renders."""
    a, b = json.loads(Path(first).read_text()), json.loads(Path(second).read_text())
    found = []
    if a["hold_only"] != b["hold_only"]:
        found.append(("hold_only", "rows_tasks"))
    for key in sorted(set(a["sections"]) | set(b["sections"])):
        if key not in a["sections"] or key not in b["sections"]:
            found.append((key, "missing"))
            continue
        found += [(key, field) for field in compare_sections(a["sections"][key], b["sections"][key])]
    for path in ("hosted", "local"):
        for profile in sorted(set(a[path]) | set(b[path])):
            left, right = a[path].get(profile, {}), b[path].get(profile, {})
            for task in sorted(set(left) | set(right)):
                for field in FIELDS:
                    if (left.get(task) or {}).get(field) != (right.get(task) or {}).get(field):
                        found.append((f"{path}:{profile}:{task}", field))
    return found


def compare(first, second):
    found = differences(first, second)
    if found:
        print("DIFF config={} field={}".format(*found[0]))
        return 1
    data = json.loads(Path(first).read_text())
    renders = sum(len(tasks) for path in ("hosted", "local") for tasks in data[path].values())
    errors = sum("error" in item for path in ("hosted", "local") for tasks in data[path].values()
                 for item in tasks.values())
    print(f"identical: {renders} renders ({errors} errors), {len(data['sections'])} rendered configurations, "
          f"hold-only policy")
    return 0


def compare_all(first, second):
    """Every differing (config, field) pair, task renders grouped per profile; exit 0 (a report, not a gate)."""
    from collections import Counter
    counts = Counter()
    for config, field in differences(first, second):
        parts = config.split(":")
        counts[(":".join(parts[:2]), field)] += 1
    for (config, field), count in sorted(counts.items()):
        print(f"DIFF config={config} field={field} count={count}")
    print(f"{len(counts)} (config, field) pairs differ")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--configs", help="directory holding the Season II submission config and profiles")
    parser.add_argument("--compare", nargs=2)
    parser.add_argument("--compare-all", nargs=2)
    parser.add_argument("--overlay", help="JSON object of robocoliseum overrides merged over every configuration")
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if args.compare_all:
        return compare_all(*args.compare_all)
    if not (args.out and args.configs):
        parser.error("--out and --configs are required to render")
    overlay = json.loads(args.overlay) if args.overlay else {}
    if not isinstance(overlay, dict):
        parser.error("--overlay must be a JSON object")
    result = render_all(Path(args.configs).resolve(), overlay)
    text = json.dumps(result, sort_keys=True, indent=1)
    if re.search(r" at 0x[0-9a-f]+", text):
        print("warning: object addresses in the render", file=sys.stderr)
    Path(args.out).write_text(text)
    renders = [item for path in ("hosted", "local") for tasks in result[path].values() for item in tasks.values()]
    errors = sum("error" in item for item in renders)
    print(f"rendered {len(renders)} ({errors} errors) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
