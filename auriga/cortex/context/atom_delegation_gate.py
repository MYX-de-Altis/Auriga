"""Gate ``atom_levels_v1``: what the actor is told when it delegates to StellarVLA-Atom and chooses the task levels.

Selected by ``wall_oss.gate = atom_levels_v1`` (requires ``wall_oss.adapter = atom`` and
``wall_oss.instruction_levels = model_choice``). Every sentence the actor reads about the Atom policy lives in this file,
so the text can be reviewed and edited without touching the WALL-OSS gate (``delegation_gate.py``).

The text states facts only, each traceable to the StellarVLA-Atom repository (f2228b0):

* three text levels, Global Task / Sub Task / Atom Task (``wall_x/model/core/atom_memory.py`` task_block);
* L1 is per arm and an atom changes whenever either arm's motion changes (``.../robodojo/atoms.py`` cut_atoms);
  an arm that does not move is written 'Keep still' (``atom_memory.STILL``);
* a demonstration is cut into a few consecutive subtasks (README, "L2 ... 每集约 4 段");
* each level dropped independently with p = 0.2 (``workspace/robodojo/atoms_base_gpt_61_sol_relabeled_50k.yml``,
  ``atom_dataset.drop_task_levels``): all three present in 0.8^3 = 51 % of samples;
* memory: head camera every 4 steps over the last 60 steps, plus first frames of earlier atoms
  (``atom_memory.recent_frames`` / ``long_term_pool``);
* the L1 command style quoted by the repository owner's evaluation harness
  (``wall_x/evaluation/robodojo/harness.py`` SYSTEM), with benchmark object names replaced by placeholders.

No benchmark task or object is named, no rule is derived from earlier results, and procedural sentences shared with
``pickplace_v9`` are copied verbatim (a test keeps them identical). The supervisor, budget and stop reasons are the
``pickplace_v9`` mechanism; the only differences are what is said about the policy and the level fields.
"""

GATE = "atom_levels_v1"

POLICY = (
    "Hand both arms to a learned visuomotor policy (StellarVLA-Atom). It runs closed-loop from the current camera images, "
    "the gripper poses, recent head-camera images and up to three text levels. It was trained on demonstrations of whole "
    "tasks in which the text always described the current moment: Global Task, the episode's task instruction; Sub Task, "
    "the step in progress (a demonstration is cut into a few consecutive steps, for example one object brought to its "
    "place); Atom Task, the current motion of each arm, which changes whenever either arm starts a new motion, so a step "
    "spans several. Atom Tasks are short commands such as 'Move the left arm towards <object>', 'Grasp <object>', "
    "'Lift <object>', 'Place <object> on <target>', 'Release <object>', 'Retract the right arm', with 'Keep still' for an "
    "arm that does not move. In training each level was left out independently with probability 0.2, so every "
    "combination occurs; all three together (about half of the samples) is the most common. ")

LEVELS = (
    "In a call the Global Task is always this episode's native task instruction. You add sub_task (a Sub Task), "
    "left_arm_motion and/or right_arm_motion (an Atom Task; an arm you leave out is told 'Keep still'), both, or neither, "
    "each as one short English command naming objects by plain appearance. Your texts stay fixed until the call "
    "returns. ")

MEMORY = {
    "episode": ("Memory: the head camera over the last 60 steps the policy ran without interruption and, carried over "
                "from earlier calls of this episode, head-camera images from where those calls started and ended (the "
                "latest 10 at most); what your own actions did between calls is not in it. "),
    "delegation": "Memory: the head camera over the last 60 steps of this call; it is empty at every call start. ",
}

# Verbatim from delegation_gate.PICKPLACE_V9 (tests/test_atom_levels.py checks they stay identical).
TASK_RULE = ("Do a step yourself when breaking a task rule there fails the episode at once (read the task rules, e.g. a "
             "height limit), and delegate at most its coarse object moves. ")
STOPPING = (
    "Stopping: every {every} policy steps a supervisor looks at the camera images since the call started and the "
    "budget used. The call ends when it judges the subtask done (stop_reason monitor_done), or when "
    "{streak} consecutive check(s) find that progress is not as expected (the same attempt repeated, no "
    "object getting closer to its end state, an object lost while nothing else progresses, or too slow for "
    "the budget left; stop_reason monitor_takeover: take over yourself); "
    "otherwise it may use at most {fraction}% of the episode's remaining native step budget (and at most {steps} "
    "steps), so that you keep a reserve to finish or correct the step yourself; you do not choose a budget. "
    "Control then returns to you with a receipt (steps used, stop reason with the supervisor's reason, IK failures) "
    "and the final observation; every step is spent from the episode's native step budget. The supervisor can be "
    "wrong, especially for near misses (an object slightly off its target or tilted): after every call verify the "
    "result yourself (images, geometry_query) before the next step, and correct it yourself.")
# Atom-specific: what 'done' means for the supervisor and its cadence when an Atom Task is sent.
SUPERVISOR_TARGET = ("The supervisor judges the most specific text you gave (the arm motions, else the Sub Task, else "
                     "the task) and checks every {every_l1} policy steps when you give an arm motion. ")

DEVELOPER = """
## Policy delegation with task levels (StellarVLA-Atom)
robot_policy_delegate gives both arms to a learned policy trained on demonstrations whose text always described the current moment on three levels: the task (always sent), the step in progress (sub_task) and each arm's current motion (left_arm_motion / right_arm_motion; an arm left out is told 'Keep still'). Each level was absent from about a fifth of the training samples. Choose which levels to give, and their text, from what you observe; the texts stay fixed until the call returns. {memory}Do a step under an instant-fail task rule yourself. A camera supervisor ends the call when the most specific text you gave looks done (monitor_done) or after {streak} consecutive check(s) with progress not as expected (monitor_takeover), otherwise after at most {fraction}% of the remaining native step budget (at most {steps} steps), keeping you a reserve; you do not choose a budget. Verify every result yourself before the next step.
"""

DEVELOPER_MEMORY = {
    "episode": "Its memory carries head-camera images from earlier calls of this episode, not your own actions. ",
    "delegation": "Its memory is empty at every call start. ",
}

FIELD_HELP = {
    "sub_task": ("Optional Sub Task (the step in progress): one short English command, 1..300 characters, naming the "
                 "object(s) and the place by plain appearance, e.g. 'Put <object> on <target>'. Omit for no Sub Task."),
    "left_arm_motion": ("Optional Atom Task for the left arm: one motion as a short English command, 1..300 characters, "
                        "e.g. 'Move the left arm towards <object>' or 'Grasp <object>'. If only the right arm has a "
                        "motion, the left arm is told 'Keep still'. Omit both arm fields for no Atom Task."),
    "right_arm_motion": ("Optional Atom Task for the right arm: one motion as a short English command, 1..300 characters, "
                         "e.g. 'Move the right arm towards <object>' or 'Release <object>'. If only the left arm has a "
                         "motion, the right arm is told 'Keep still'. Omit both arm fields for no Atom Task."),
}

LEVEL_FIELDS = ("sub_task", "left_arm_motion", "right_arm_motion")
MAX_LEVEL_CHARS = 300

EXAMPLES = [dict(observation_id="obs_1", sub_task="<the step in progress>",
                 left_arm_motion="<one motion of the left arm>",
                 subtask_note="<which step this is and the expected end state>")]


def _render(template, steps, every, streak, fraction, every_l1):
    return template.replace("{fraction}", str(int(round(fraction * 100)))).format(
        steps=steps, every=every, streak=streak, every_l1=every_l1)


def tool_description(steps=2000, every=72, streak=1, fraction=0.8, every_l1=24, memory="episode"):
    return _render(POLICY + LEVELS + MEMORY[memory] + TASK_RULE + STOPPING + " " + SUPERVISOR_TARGET.rstrip(),
                   steps, every, streak, fraction, every_l1)


def developer_text(steps=2000, every=72, streak=1, fraction=0.8, every_l1=24, memory="episode"):
    return _render(DEVELOPER.replace("{memory}", DEVELOPER_MEMORY[memory]), steps, every, streak, fraction, every_l1)


def adjust_schema(schema):
    """The robot_policy_delegate input schema at this gate: no instruction (the Global Task is the native task text), the
    optional level fields instead."""
    schema["properties"].pop("instruction", None)
    for name in LEVEL_FIELDS:
        schema["properties"][name] = dict(type="string", minLength=1, maxLength=MAX_LEVEL_CHARS)
    schema["required"] = ["observation_id"]
    return schema
