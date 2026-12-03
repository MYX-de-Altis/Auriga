"""scripts/robocasa_identity_render.py: the archived-payload reader, the difference report, the development
condition's startup payload (tests/fixtures/robocasa_dev_startup.json) with its scan for task truth, the episode end and
episode identity, the official condition, which renders the same payload, and the technical-report condition's payload
(tests/fixtures/robocasa_report_startup.json), whose compared fields are those of revision 48f64ee's v1-parity
condition and which discloses exactly what that condition gives the actor."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "tests/fixtures/robocasa_dev_startup.json"
REPORT = ROOT / "tests/fixtures/robocasa_report_startup.json"
GROUP = ROOT / "benchmarks/robocasa365-target50-dev/group.json"
# What no model-visible startup text of the compliant condition may contain: the privileged task predicates and their
# tools, the success check, any statement of the episode end (also as an unbounded budget label), a continuation text
# that calls the task unfinished, a non-official camera, a statement that robot_action is unavailable, and the episode
# identity as JSON keys (task class names are checked separately).
FORBIDDEN = ("task_progress", "success_criteria", "_check_success", "terminal condition", "ends automatically",
             "ignore_done", "任务还没完成", "navview", "not available for this backend", '"seed"', '"split"')
# Memory offered across tasks or episodes: also forbidden under the profile, whose operation memory is the episode's own.
PROFILE_FORBIDDEN = FORBIDDEN + ("cross-task", "across tasks", "across episodes")
# Every model-visible startup field of a render: the task prompt, the developer instructions (they carry the startup
# capabilities), the registry catalogue, the Codex dynamic tools, the complete thread/start and first turn/start
# parameters, and a full robot_capabilities read.
VISIBLE = ("prompt", "developer_instructions", "catalog", "dynamic_tools", "thread_start", "first_turn",
           "capabilities_full")


def load_script():
    spec = importlib.util.spec_from_file_location("robocasa_identity_render", ROOT / "scripts/robocasa_identity_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = load_script()


def visible_strings(payload):
    """(field, string) for every string of the model-visible fields of a render, object keys included."""
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from walk(item)
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)
        elif isinstance(value, str):
            yield value
    return [(field, text) for field in VISIBLE for text in walk(payload[field])]


def leaks(payload, task_names, forbidden=PROFILE_FORBIDDEN):
    """Every forbidden substring, task class name and identity key found in the model-visible fields of a render."""
    found = set()
    for field, text in visible_strings(payload):
        found.update((field, word) for word in forbidden + tuple(task_names) if word in text)
        found.update((field, f"key:{text}") for key in ("seed", "split", "task") if text == key)
    return sorted(found)


def tool(name, description="d", defer=False):
    value = dict(type="function", name=name, description=description, inputSchema={"type": "object"})
    if defer:
        value["deferLoading"] = True
    return value


class ArchivedPayloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, records):
        path = self.root / "codex-raw.jsonl"
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return path

    def test_the_first_sent_thread_start_and_turn_start_are_the_reference_with_the_run_scrubbed(self):
        run = "/runs/r1/c0123456789ab"
        tools = [tool("robot_action"), dict(type="namespace", name="auriga", description="n",
                                              tools=[tool("robot_capabilities", defer=True)])]
        path = self.write([
            dict(direction="received", message=dict(method="thread/start", params=dict(developerInstructions="no"))),
            dict(direction="sent", message=dict(id=1, method="thread/start", params=dict(
                cwd=run + "/actor", developerInstructions=f"Read {run}/private/actor-source.", dynamicTools=tools,
                model="gpt-6-astra", config=dict(model_reasoning_effort="high")))),
            dict(direction="sent", message=dict(id=2, method="turn/start", params=dict(threadId="t", input=[
                dict(type="text", text="Complete the following native RoboCasa365 task: Open the drawer."),
                dict(type="image", url="data:")]))),
            dict(direction="sent", message=dict(id=3, method="turn/start", params=dict(threadId="t", input=[
                dict(type="text", text="later turn")]))),
            dict(direction="sent", message=dict(id=4, method="thread/start", params=dict(developerInstructions="helper")))])
        payload = render.archived_payload(path)
        self.assertEqual(payload["developer_instructions"], "Read <root>/run/private/actor-source.")
        self.assertEqual(payload["dynamic_tools"], tools)
        self.assertEqual(payload["prompt"], "Complete the following native RoboCasa365 task: Open the drawer.")
        self.assertEqual(payload["thread_settings"], dict(model="gpt-6-astra", effort="high"))
        self.assertEqual(payload["thread_start"]["cwd"], "<root>/run/actor")
        self.assertEqual(payload["thread_start"]["dynamicTools"], tools)
        self.assertEqual(payload["first_turn"], dict(input=[
            dict(type="text", text="Complete the following native RoboCasa365 task: Open the drawer."),
            dict(type="image", url="data:")]))                         # the per-run threadId is not compared

    def test_a_log_without_a_sent_thread_start_is_refused(self):
        with self.assertRaises(SystemExit):
            render.archived_payload(self.write([dict(direction="received", message=dict(method="turn/started"))]))


class DifferenceTests(unittest.TestCase):
    def test_every_text_tool_and_order_difference_is_reported(self):
        reference = dict(prompt="task\nbudget", developer_instructions="a\nb\nc",
                         thread_settings=dict(model="gpt-6-astra", effort="high"),
                         dynamic_tools=[tool("x"), tool("y"), dict(type="namespace", name="auriga", description="n",
                                                                   tools=[tool("z", defer=True)])],
                         catalog=[tool("x"), tool("z", defer=True), tool("y")])
        same = json.loads(json.dumps(reference))
        self.assertEqual(render.differences(same, reference), [])
        changed = json.loads(json.dumps(reference))
        changed["developer_instructions"] = "a\nB\nc"
        changed["thread_settings"]["effort"] = "xhigh"
        changed["dynamic_tools"][2]["tools"][0]["description"] = "changed"
        changed["catalog"] = [tool("x"), tool("y"), tool("z", defer=True)]
        found = render.differences(changed, reference)
        self.assertEqual(len(found), 4, found)
        self.assertTrue(found[0].startswith("thread_settings: render"))
        self.assertTrue(found[1].startswith("developer_instructions: text differs") and "-b" in found[1] and "+B" in found[1])
        self.assertTrue(found[2].startswith("dynamic_tools: auriga/z.description differs"))
        self.assertTrue(found[3].startswith("catalog: tool order/names differ"))
        # Only the fields a reference carries are compared (a catalogue has no instructions).
        self.assertEqual(render.differences(changed, dict(catalog=changed["catalog"])), [])

    def test_archived_references_ignore_key_order_but_not_list_order(self):
        rendered = dict(thread_start=dict(model="m", config=dict(a=1, b=2)),
                        dynamic_tools=[dict(name="x", inputSchema=dict(type="object", properties={}))])
        archived = dict(thread_start=dict(config=dict(b=2, a=1), model="m"),
                        dynamic_tools=[dict(inputSchema=dict(properties={}, type="object"), name="x")])
        self.assertEqual(render.differences(rendered, archived, ordered=False), [])
        found = render.differences(rendered, archived)
        self.assertEqual(len(found), 2, found)                      # against a render, key order counts
        archived["dynamic_tools"].append(dict(name="y"))
        self.assertTrue(render.differences(rendered, archived, ordered=False)[0].startswith(
            "dynamic_tools: tool order/names differ"))
        # A partial reference: only the fields both sides carry are compared.
        self.assertEqual(render.differences(dict(prompt="p"), dict(prompt="p", thread_start={})), [])

    def test_compare_exits_one_on_any_difference(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = Path(directory, "left.json"), Path(directory, "right.json")
            left.write_text(json.dumps(dict(prompt="p", developer_instructions="i", dynamic_tools=[tool("x")])))
            right.write_text(json.dumps(dict(prompt="p", developer_instructions="i", dynamic_tools=[tool("x")])))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(render.main(["compare", str(left), "--render", str(right)]), 0)
            self.assertIn("0 difference(s)", output.getvalue())
            right.write_text(json.dumps(dict(prompt="q", developer_instructions="i", dynamic_tools=[tool("x")])))
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(render.main(["compare", str(left), "--render", str(right)]), 1)
            self.assertIn("prompt: text differs", output.getvalue())


class DevPayloadTests(unittest.TestCase):
    """configs/robocasa-dev.json renders its golden startup payload, and none of its model-visible startup text names
    task predicates, the success check, the episode end, a non-official camera, a task class name or the episode's seed
    and split; cells whose public task rules describe a fixture pass the same scan."""

    @classmethod
    def setUpClass(cls):
        cls.tasks = json.loads(GROUP.read_text())["tasks"]

    def test_the_dev_condition_renders_its_golden_payload(self):
        golden = json.loads(DEV.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]),
                         ("port", "configs/robocasa-dev.json", None))
        rendered = render.render_payload(condition="dev", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))

    def test_the_rules_their_sentence_and_the_robot_action_contract(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from auriga.cortex.context.robocasa_guidance import task_rules_rule
        from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools
        golden = json.loads(DEV.read_text())
        rules = robocasa_public_task_rules("OpenDrawer")["text"]
        anchor = "Do not read simulator files or evaluator state."
        self.assertIn(anchor + "\n" + rules + "\nCurrent native execution budget: ", golden["prompt"])
        self.assertEqual(golden["prompt"].count(rules), 1)
        sentence = task_rules_rule(object_table=True, world_points=True)
        self.assertEqual(golden["developer_instructions"].count(sentence + "\nRobot runtime capabilities\n"), 1)
        self.assertEqual(golden["thread_start"]["developerInstructions"], golden["developer_instructions"])
        self.assertEqual(golden["thread_start"]["dynamicTools"], golden["dynamic_tools"])
        self.assertEqual(golden["first_turn"]["input"], [dict(type="text", text=golden["prompt"])])
        action = next(tool for tool in golden["catalog"] if tool["name"] == "robot_action")
        expected = make_robocasa_tools(RoboCasaToolPort(None, None, None),
                                       cameras=("agentview", "agentview_right", "wrist"), world_maps=True,
                                       stage_steps=True, step_limit=True, step_estimates=True, speed_control=True,
                                       step_economy=True, carry_safety=True)[-1]
        self.assertEqual(json.dumps(action), json.dumps(expected.definition))        # key order counts
        self.assertEqual(expected.api_version, "2.2")
        for text in ("Step economy is on", "Carry safety is on."):
            self.assertIn(text, action["description"])

    def test_no_model_visible_startup_text_names_task_truth_the_episode_end_or_its_identity(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from test_robocasa_task_rules import EPISODE_END, internal_names
        self.assertEqual(len(self.tasks), 50)
        self.assertEqual(leaks(json.loads(DEV.read_text()), self.tasks), [])
        cells = (("TurnOnSinkFaucet", 2, "Turn on the sink faucet."),
                 ("TurnOffStove", 2, "Turn off the front left burner."), ("CloseFridge", 2, "Close the fridge door."))
        for task, seed, instruction in cells:
            with self.subTest(task=task):
                rendered = render.render_payload(condition="dev", task=task, seed=seed, instruction=instruction,
                                                 ignore_local_config=True)
                self.assertEqual(leaks(rendered, self.tasks), [])
                self.assertIn(instruction, rendered["prompt"])         # the language instruction is the task given
                rules = rendered["prompt"].split("Do not read simulator files or evaluator state.\n", 1)[1]
                rules = rules.split("\nCurrent native execution budget: ", 1)[0]
                self.assertEqual(rules, robocasa_public_task_rules(task)["text"])
                self.assertEqual(internal_names(rules, self.tasks), [])
                self.assertEqual([word for word in EPISODE_END if word in rules], [])

    def test_without_the_observation_record_no_world_point_read_is_published_and_the_text_stays_clean(self):
        # The same contract without the world-point reads and object_table (a development arm outside the profile,
        # which requires the observation record) is clean too.
        names = [tool["name"] for tool in json.loads(DEV.read_text())["catalog"]]
        self.assertLessEqual({"back_project_batch", "query_world_map", "object_table"}, set(names))
        with tempfile.TemporaryDirectory() as directory:
            document = json.loads((ROOT / "configs/robocasa-dev.json").read_text())
            document["robocasa"].update(compliance="none", state_record="none", object_table=False)
            path = Path(directory) / "robocasa-without-world-points.json"
            path.write_text(json.dumps(document))
            rendered = render.render_payload(config=path, ignore_local_config=True)
        names = [tool["name"] for tool in rendered["catalog"]]
        self.assertFalse({"back_project_batch", "query_world_map", "object_table"} & set(names))
        self.assertNotIn("World points", rendered["developer_instructions"])
        self.assertEqual(leaks(rendered, self.tasks, FORBIDDEN), [])                # outside the profile: shared memory
        self.assertIn("cross-task", rendered["developer_instructions"])

    def test_the_scan_finds_what_it_looks_for(self):
        payload = json.loads(DEV.read_text())
        payload["prompt"] += " task_progress success_criteria ends automatically OpenDrawer"
        payload["thread_start"] = dict(payload["thread_start"], seed=2)
        payload["capabilities_full"] += ' "split": "target", navview'
        found = {word for _, word in leaks(payload, self.tasks)}
        self.assertLessEqual({"task_progress", "success_criteria", "ends automatically", "OpenDrawer", "key:seed",
                              '"split"', "navview"}, found)

    def test_an_unknown_condition_is_refused(self):
        with self.assertRaises(SystemExit):
            render.render_payload(condition="unknown")


class ReportPayloadTests(unittest.TestCase):
    """configs/robocasa-report.json (the technical-report condition) renders its golden startup payload. Unlike the
    compliant conditions it gives the actor the task feedback and the episode identity the measured v1 condition gave:
    the scan finds them, and nothing else changes between its fields."""

    def test_the_report_condition_renders_its_golden_payload(self):
        golden = json.loads(REPORT.read_text())
        self.assertEqual((golden["tree"], golden["config"], golden["local_config"]),
                         ("port", "configs/robocasa-report.json", None))
        rendered = render.render_payload(condition="report", ignore_local_config=True)
        self.assertEqual(render.differences(rendered, golden), [])         # a render: key order counts
        self.assertEqual(set(rendered), set(golden))
        self.assertEqual(rendered["cell"], dict(task="OpenDrawer", seed=2, instruction="Open the drawer.",
                                                map_window_steps=25))

    def test_the_payload_discloses_what_the_measured_condition_disclosed(self):
        golden = json.loads(REPORT.read_text())
        found = {word for _, word in leaks(golden, json.loads(GROUP.read_text())["tasks"], FORBIDDEN)}
        # Task feedback, the episode end, the v1 continuation wording's stage budget label, the navview camera, the
        # frozen contract's defect and the episode identity (capabilities task, split and seed).
        self.assertLessEqual({"task_progress", "success_criteria", "_check_success", "terminal condition",
                              "ends automatically", "ignore_done", "navview", "not available for this backend",
                              '"seed"', '"split"', "OpenDrawer"}, found)
        names = [tool["name"] for tool in golden["catalog"]]
        self.assertEqual(names[-6:], ["back_project_batch", "query_world_map", "robot_action", "success_criteria",
                                      "task_progress", "object_table"])
        self.assertIn("The environment ends execution automatically on its terminal condition.", golden["prompt"])
        self.assertIn("\n\nHarness instructions\n", golden["developer_instructions"])   # the robot briefing first
        self.assertEqual(golden["thread_settings"], dict(model="gpt-6-astra", effort="high"))

    def test_the_model_aliases_are_not_model_visible(self):
        # The report file forwards gpt-6-astra unchanged; 48f64ee's parity file aliased it. Neither reaches the payload.
        with tempfile.TemporaryDirectory() as directory:
            document = json.loads((ROOT / "configs/robocasa-report.json").read_text())
            document["model"]["request_model_aliases"].append("gpt-6-astra=gpt-6.2-astra")
            path = Path(directory) / "robocasa-report-aliased.json"
            path.write_text(json.dumps(document))
            rendered = render.render_payload(config=path, ignore_local_config=True)
        self.assertEqual(render.differences(rendered, json.loads(REPORT.read_text())), [])


class OfficialPayloadTests(unittest.TestCase):
    """configs/robocasa-official.json (the development condition with split pretrain and the official sequential
    trial protocol, trial 0 on the fixture's trial kitchen) shows the actor exactly the development payload."""

    def test_the_official_condition_renders_the_dev_golden_payload(self):
        golden = json.loads(DEV.read_text())
        rendered = render.render_payload(condition="official", ignore_local_config=True)
        self.assertEqual(rendered["config"], "configs/robocasa-official.json")
        self.assertEqual(render.differences(rendered, golden), [])          # a render: key order counts
        self.assertEqual({key: value for key, value in rendered.items() if key != "config"},
                         {key: value for key, value in golden.items() if key != "config"})


if __name__ == "__main__":
    unittest.main()
