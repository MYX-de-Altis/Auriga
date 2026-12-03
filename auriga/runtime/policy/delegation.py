"""Whole-subtask delegation to an external closed-loop policy (WALL-OSS via XPolicyLab).

The actor stays the planner. When it judges a subtask worth handing over it calls
``robot_policy_delegate``; this module then runs the policy's own loop:

    capture native inputs -> infer a chunk -> execute up to replan_steps rows as
    one EEChunkAction through Harness.execute -> repeat

until the step budget is spent, the episode ends, the policy fails or times out,
a chunk is not completed (including a native IK safety stop), the run is
stopping, the native budget is exhausted, or, at a supervised gate, the camera
supervisor (runtime/policy/progress_monitor.py) judges the subtask done or the
progress not as expected. Every chunk is an ordinary recorded
action with its own request, receipt and terminal observation; nothing bypasses
the single physical admission point. Policy inputs (raw RGB and EE state) go only
to the policy bridge. The actor receives a compact receipt plus the final
observation; evaluator state and success are never reported.

Each delegation is logged for gate research: ``policy_delegation_request`` and
``policy_delegation_receipt`` records, and ``policy_delegation.started`` /
``policy_delegation.finished`` events (source ``policy_delegation``) carrying the
correlation (thread, turn, tool call), the arguments, the outcome, steps and the
actor token-usage snapshot at both ends. See docs/design/policy-delegation.md.
"""
import json
import time

from ...core.contracts import canonical, digest
from ...core.presentation.feedback_delivery import execution_unconfirmed
from ...core.tool_output import StructuredText, ToolResponse, output_contract_error
from ...cortex.context import atom_delegation_gate
from ...cortex.context.delegation_gate import (call_budget, fixed_budget, level_fields, motions_only,
                                                   requires_instruction, supervised)
from . import atom_levels
from .gripper_events import SIDES, GripperTracker
from ...robot.model.arx_contract import EE_CHUNK_POSE_CONVENTION, FRAME_ID
from .progress_monitor import GptProgressMonitor, SEQUENCE_HISTORY
from .policy_capture import capture_path, capture_summary, discard_policy_capture

# Camera-supervisor stops (runtime/policy/progress_monitor.py); like max_policy_steps they end a delegation as finished.
MONITOR_STOP_REASONS = ("monitor_done", "monitor_takeover")
# wall_oss.atom_level_updates = gripper: the last motion of the call's motion list ended with a gripper event.
MOTIONS_DONE = "motions_done"
FINISHED_STOP_REASONS = ("max_policy_steps", "episode_ended", "native_budget_exhausted", MOTIONS_DONE,
                         *MONITOR_STOP_REASONS)
CAMERA_IDS = ("cam_head", "cam_left_wrist", "cam_right_wrist")

POLICY_IDENTITY = dict(policy="wall-oss-1.0-lite-robodojo", protocol="xpolicylab-ws", adapter="WallX",
                       action_space="native dual-arm EE pose (xyz + qwxyz, env_origin) and gripper opening")
ATOM_POLICY_IDENTITY = dict(POLICY_IDENTITY, policy="stellarvla-atom-robodojo", adapter="Atom")


def _omits_global_task(settings):
    """wall_oss.atom_global_task = omit (gate atom_l1_v1): the policy reads the Sub Task and Atom Task only."""
    return getattr(settings, "atom_global_task", "send") == "omit"


def _motion_list(settings):
    """wall_oss.atom_level_updates = gripper at gate atom_l1_v1: a call carries the motions of one step (next_motions)."""
    return motions_only(settings.gate) and getattr(settings, "atom_level_updates", "fixed") == "gripper"


def _holds(settings):
    """wall_oss.atom_l1_min_motions = 2 (with a motion list): every call gives at least two motion items, and a
    next_motions item may be a hold item (runtime/policy/atom_levels.is_hold)."""
    return _motion_list(settings) and getattr(settings, "atom_l1_min_motions", 1) >= 2


def _hold_steps(settings):
    """Executed policy steps of a hold item: wall_oss.atom_l1_hold_steps, by default one replan chunk."""
    return getattr(settings, "atom_l1_hold_steps", None) or settings.replan_steps


def policy_identity(settings):
    """Provenance of the policy behind wall_oss.server_url (wall_oss.adapter)."""
    return ATOM_POLICY_IDENTITY if getattr(settings, "adapter", "wallx") == "atom" else POLICY_IDENTITY


def _request(args, settings, native_remaining=None):
    listed = _motion_list(settings)
    if args.get("next_motions") is not None and not listed:
        raise ValueError("next_motions_unavailable_at_this_setting: give one motion per call")
    if not listed and any(args.get(name) is not None for name in atom_levels.END_FIELDS):
        raise ValueError("arm_ends_on_unavailable_at_this_setting: give the arm motions only")
    # wall_oss.atom_level_updates = gripper: n motion items get n times the single-motion budget (same share rule).
    following = (atom_levels.normalize_next_motions(args.get("next_motions"), holds=_holds(settings)) if listed
                 else [])
    motions = 1 + len(following)
    fixed = call_budget(settings, native_remaining, motions) if listed else call_budget(settings, native_remaining)
    # At a supervised gate the run fixes the budget from the remaining native budget; a supplied value is ignored.
    budget = fixed if fixed is not None else args.get("max_policy_steps",
                                                      min(settings.default_policy_steps, settings.max_policy_steps))
    bound = settings.call_budget_max_steps * motions if fixed_budget(settings.gate) else settings.max_policy_steps
    if type(budget) is not int or not 1 <= budget <= bound:
        raise ValueError(f"invalid_max_policy_steps: expected integer 1..{settings.max_policy_steps}")
    if requires_instruction(settings.gate) and not (isinstance(args.get("instruction"), str) and args["instruction"].strip()):
        if settings.gate == atom_delegation_gate.GATE_L3L2:
            raise ValueError("instruction_required: write the step in progress as one sentence")
        raise ValueError("instruction_required: write the policy instruction (native task wording or one object's complete action)")
    request = dict(observation_id=args["observation_id"], instruction=args.get("instruction"),
                   subtask_note=args.get("subtask_note"), max_policy_steps=budget)
    if level_fields(settings.gate):
        # atom_levels_v1: the Global Task is the native task text; the actor writes only the optional level fields.
        if args.get("instruction") is not None:
            raise ValueError("instruction_not_used_at_this_gate: give sub_task and left_arm_motion / right_arm_motion"
                             if motions_only(settings.gate) else
                             "instruction_not_used_at_this_gate: give sub_task / left_arm_motion / right_arm_motion")
        if motions_only(settings.gate):
            # atom_l1_v1: one arm motion per call, sent with its step and the native task text (all three levels;
            # L2 + L1 only under wall_oss.atom_global_task = omit).
            if args.get("sub_task") is None:
                raise ValueError("sub_task_required: give the step this motion belongs to")
            if args.get("left_arm_motion") is None and args.get("right_arm_motion") is None:
                raise ValueError("arm_motion_required: give left_arm_motion and/or right_arm_motion")
        atom_levels.normalize(args)  # validate before admission; scrubbed again when the call is admitted
        request.update({name: args.get(name) for name in atom_levels.FIELDS})
        if listed:
            # The first motion's declared end events (left_arm_ends_on / right_arm_ends_on), then the following items.
            request.update(atom_levels.normalize_ends(args))
            if _holds(settings):
                # wall_oss.atom_l1_min_motions = 2: the first motion and at least one following item (or a hold item).
                error = atom_levels.min_motions_error(motions, settings.atom_l1_min_motions)
                if error is not None:
                    raise ValueError(error)
            request["next_motions"] = following
    elif any(args.get(name) is not None for name in atom_levels.FIELDS):
        raise ValueError("task_level_fields_unavailable_at_this_gate")
    return request


def _stored(harness, delegation_id):
    request = harness.store.read("policy_delegation_request", delegation_id)
    try:
        receipt = harness.store.read("policy_delegation_receipt", delegation_id)
    except KeyError:
        # Started but never finished (for example the gateway restarted mid-loop).
        receipt = dict(delegation_id=delegation_id, status="unknown", stop_reason="chunk_unknown",
                       stop_detail="delegation_has_no_terminal_receipt")
    return _result(harness, request["public"], receipt)


def _result(harness, request, receipt):
    current = harness.latest["observation_id"] if harness.latest else None
    return dict(request=request, receipt=receipt, current_observation_id=current,
                result_observation_is_current=current is not None and receipt.get("final_observation_id") == current)


def _last_action(row):
    if row is None:
        return None
    return {side: dict(position_m=row[side + "_ee_pose"][:3], quaternion_wxyz=row[side + "_ee_pose"][3:],
                       gripper_command=row[side + "_ee_joint_state"][0]) for side in ("left", "right")}


def _stop_from_bridge(error):
    return ("policy_timeout" if getattr(error, "timeout", False) else "policy_error", str(error)[:500])


def run_delegation(harness, args, correlation):
    settings = harness.config.wall_oss
    # A supervised gate sizes the call from the rest of the episode's native budget; the none gate ignores this value.
    request = _request(args, settings, harness.action_budget().get("native_steps_remaining"))
    delegation_id = args.get("delegation_id") or "delegation-" + correlation["tool_call_id"]
    store = harness.store
    with harness.policy_lock:
        try:
            previous = store.read("policy_delegation_request", delegation_id)
        except KeyError:
            previous = None
        if previous is not None:
            if fixed_budget(settings.gate):
                # The remaining episode budget changes after execution. Replays retain
                # the original admission's bound while still comparing caller intent.
                request['max_policy_steps'] = previous['request']['max_policy_steps']
            if previous["request"] != request:
                raise ValueError("delegation_id_content_conflict")
            return _stored(harness, delegation_id)
        # Admission: nothing is recorded or executed when any of these fail.
        harness.task_planning.require(harness.identity)
        policy = harness.delegate_policy
        if policy is None:
            raise ValueError("wall_oss_not_enabled_for_run")
        if harness.latest is None or request["observation_id"] != harness.latest["observation_id"]:
            raise ValueError("stale_observation")
        with harness.lock:
            if not harness.accepting:
                raise ValueError("run_stopping_or_reconciliation_required")
            if harness.active_action:
                raise ValueError("action_writer_busy")
        wired = motions = ends = holds = None
        if level_fields(settings.gate):
            # Global Task = the episode's native task instruction (required non-empty by the Atom server).
            native = harness.latest.get("task_instruction")
            native = harness.actor_presentation.present_text(native).strip() if isinstance(native, str) else ""
            if not native:
                raise ValueError("native_task_instruction_unavailable: the Global Task is the native task instruction")
            chosen = atom_levels.normalize(request, harness.actor_presentation.present_text)
            wired = atom_levels.wire(native, chosen)
            if _motion_list(settings):
                # The motion list: the first motion (the arm fields) and the following items, scrubbed like them.
                following = atom_levels.normalize_next_motions(request.get("next_motions"),
                                                               harness.actor_presentation.present_text,
                                                               holds=_holds(settings))
                motions = [wired["atom"]] + [atom_levels.item_atom(item) for item in following]
                # Declared end event per arm and motion ({left, right}: close / open / none).
                ends = [atom_levels.item_ends(request)] + [atom_levels.item_ends(item) for item in following]
                if _holds(settings):
                    # wall_oss.atom_l1_min_motions = 2: which items are hold items (never the first motion).
                    holds = [False] + [atom_levels.is_hold(item) for item in following]
            # wall_oss.atom_global_task = omit: the policy client still sends the native text (as the request's
            # instruction) but the server leaves the Global Task line out, so the rendered block leaves it out too.
            instruction = atom_levels.render(wired, omit_global_task=_omits_global_task(settings))
            source = "actor_levels"
        elif request["instruction"] is not None:
            instruction, source = request["instruction"], "actor"
        else:
            instruction, source = harness.latest.get("task_instruction"), "native_task"
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("native_task_instruction_unavailable: pass instruction explicitly")
        instruction = harness.actor_presentation.present_text(instruction).strip()
        if not instruction:
            raise ValueError("policy_instruction_empty_after_scrubbing")
        public = dict(request, delegation_id=delegation_id, instruction=instruction, instruction_source=source,
                      replan_steps=settings.replan_steps, based_on_observation_id=request["observation_id"])
        levels = None
        if getattr(settings, "adapter", "wallx") == "atom":
            # Atom reads task levels: the native task text (L3 under instruction_levels l3_l2 / model_choice) travels
            # with every request of this delegation. Observer-only: the actor-facing request record stays unchanged
            # (at model_choice its instruction is the rendered task block the policy reads).
            native = harness.latest.get("task_instruction")
            native = harness.actor_presentation.present_text(native).strip() if isinstance(native, str) else ""
            levels = dict(instruction_levels=settings.instruction_levels, task_instruction=native or None)
            if wired is not None:
                levels["wire"] = wired
            if getattr(settings, "atom_memory", "delegation") != "delegation":
                levels["atom_memory"] = settings.atom_memory
            if _omits_global_task(settings):
                # The policy reads only L2 + L1; task_instruction above is still what the request carries.
                levels["atom_global_task"] = "omit"
            if motions is not None:
                levels["motions"], levels["motion_ends"] = motions, ends
            if holds is not None:
                levels["motion_holds"] = holds
        task_id = harness.config.run.task
        started = time.monotonic()
        record = dict(request=request, public=public, policy=policy_identity(settings), task_id=task_id,
                      gate=settings.gate, correlation=correlation)
        if levels is not None:
            record["policy_task_levels"] = levels
        store.save("policy_delegation_request", delegation_id, record)
        store.event("policy_delegation.started", dict(delegation_id=delegation_id, arguments=args, request=public,
            gate=settings.gate, task_id=task_id, action_budget=harness.action_budget(),
            token_usage=store.read_state("runtime", "token_usage")), correlation, source="policy_delegation")
        tokens_before = store.read_state("runtime", "token_usage")
        receipt, observer = _closed_loop(harness, policy, settings, public, task_id, correlation,
                                         task_instruction=(levels or {}).get("task_instruction"), atom=levels is not None,
                                         wired=wired, motions=motions, ends=ends, holds=holds)
        receipt["action_budget"] = harness.action_budget()
        store.save("policy_delegation_receipt", delegation_id, receipt)
        elapsed = time.monotonic() - started
        tokens_after = store.read_state("runtime", "token_usage")
        call = gate_log(settings.gate, public, receipt, tokens_before, tokens_after, elapsed, correlation)
        call["monitor"] = monitor_mode(settings)
        call["monitor_summary"] = receipt.get("monitor")
        if levels is not None and _omits_global_task(settings):
            call["atom_global_task"] = "omit"
        store.event("policy_delegation.finished", dict(delegation_id=delegation_id, receipt=receipt, **observer,
            elapsed_s=elapsed, token_usage=tokens_after, gate_log=call), correlation, source="policy_delegation")
        _update_episode_summary(store, settings.gate, call)
        return _result(harness, public, receipt)


def _total_tokens(snapshot):
    total = (snapshot or {}).get("total") if isinstance(snapshot, dict) else None
    value = total.get("total_tokens") if isinstance(total, dict) else None
    return value if type(value) is int else None


def gate_log(gate, public, receipt, tokens_before, tokens_after, elapsed_s, correlation):
    """One compact record per delegation for gate analysis (observer only, never shown to the actor)."""
    ik = receipt.get("ik_failed_steps") or {}
    return dict(delegation_id=public["delegation_id"], gate=gate, turn_id=correlation.get("turn_id"),
                tool_call_id=correlation.get("tool_call_id"), instruction=public["instruction"],
                instruction_source=public["instruction_source"], max_policy_steps=public["max_policy_steps"],
                policy_steps_used=receipt.get("policy_steps_used"), inference_calls=receipt.get("inference_calls"),
                status=receipt.get("status"), stop_reason=receipt.get("stop_reason"),
                stop_detail=receipt.get("stop_detail"), ik_failed_steps=dict(ik), ik_failed_total=sum(v for v in ik.values() if type(v) is int),
                native_steps_used_after=(receipt.get("action_budget") or {}).get("native_steps_used"),
                total_tokens_before=_total_tokens(tokens_before), total_tokens_after=_total_tokens(tokens_after),
                token_usage_before=tokens_before, token_usage_after=tokens_after, elapsed_s=round(elapsed_s, 3),
                **({"motions": _motions_summary(receipt)} if "motions_given" in receipt else {}))


def _motions_summary(receipt):
    """wall_oss.atom_level_updates = gripper: motion items given and reached, the switches by trigger, the declared end
    events that fired and the gripper transitions that ended nothing."""
    triggers = [update.get("trigger") for update in receipt.get("atom_updates") or []]
    summary = dict(given=receipt["motions_given"], reached=receipt.get("motion_reached"),
                   gripper_event=triggers.count("gripper_event"), supervisor_done=triggers.count("supervisor_done"),
                   end_events=len(receipt.get("end_events") or []),
                   ignored_events=len(receipt.get("ignored_gripper_events") or []))
    if "holds_given" in receipt:
        # wall_oss.atom_l1_min_motions = 2: hold_elapsed counts the switches after a hold; holds counts the hold items
        # given, reached and run to their end (hold_elapsed, also as the last item of the call).
        summary["hold_elapsed"] = triggers.count("hold_elapsed")
        summary["holds"] = dict(given=receipt["holds_given"], reached=receipt["holds_reached"],
                                elapsed=sum(1 for hold in receipt.get("holds") or [] if hold.get("end") == "hold_elapsed"))
    return summary


def _update_episode_summary(store, gate, call):
    """Per-episode totals under state runtime/policy_delegation; copied into summary.json at episode end."""
    summary = store.read_state("runtime", "policy_delegation") or dict(
        gate=gate, delegations=0, policy_native_steps=0, ik_failed_steps=0, stop_reasons={}, calls=[])
    summary.setdefault("policy_budget_steps", 0)
    summary["delegations"] += 1
    summary.setdefault("monitor", call.get("monitor", "none"))
    for key in ("monitor_checks", "monitor_errors", "monitor_tokens", "monitor_stops"):
        summary.setdefault(key, 0)
    monitor = call.get("monitor_summary") or {}
    summary["monitor_checks"] += monitor.get("checks", 0)
    summary["monitor_errors"] += monitor.get("errors", 0)
    summary["monitor_tokens"] += monitor.get("total_tokens", 0)
    if call["stop_reason"] in MONITOR_STOP_REASONS:
        summary["monitor_stops"] += 1
    summary["policy_budget_steps"] += call["max_policy_steps"] or 0
    summary["policy_native_steps"] += call["policy_steps_used"] or 0
    summary["ik_failed_steps"] += call["ik_failed_total"]
    reason = call["stop_reason"] or "unknown"
    summary["stop_reasons"][reason] = summary["stop_reasons"].get(reason, 0) + 1
    entry = dict({key: call.get(key) for key in ("delegation_id", "instruction", "policy_steps_used",
        "max_policy_steps", "stop_reason", "stop_detail", "ik_failed_total", "total_tokens_before", "total_tokens_after",
        "native_steps_used_after")}, monitor=monitor or None)
    if call.get("motions") is not None:
        # wall_oss.atom_level_updates = gripper only (other settings keep the record unchanged).
        entry["motions"] = call["motions"]
        advances = summary.setdefault("motion_advances", dict(gripper_event=0, supervisor_done=0))
        if "hold_elapsed" in call["motions"]:
            advances.setdefault("hold_elapsed", 0)
        for key in advances:
            advances[key] += call["motions"].get(key, 0)
        if "holds" in call["motions"]:
            holds = summary.setdefault("motion_holds", dict(calls_with_hold=0, given=0, reached=0, elapsed=0))
            holds["calls_with_hold"] += 1 if call["motions"]["holds"]["given"] else 0
            for key in ("given", "reached", "elapsed"):
                holds[key] += call["motions"]["holds"][key]
    summary["calls"].append(entry)
    store.set_state("runtime", "policy_delegation", summary)


def episode_key(harness):
    """One RoboDojo episode of this run (a reset renews episode_id / env_generation): wall_oss.atom_memory = episode
    continues one Atom episode across the delegations that share this key."""
    identity = getattr(harness, "identity", None) or {}
    return "/".join(str(identity.get(key)) for key in ("run_id", "episode_id", "env_generation"))


def _initial_grippers(harness):
    """Commanded gripper per arm in the current observation (robot_state goal_normalized, else command_normalized);
    None where unavailable (the tracker then starts from the first predicted row)."""
    values = dict(left=None, right=None)
    try:
        _, data = harness.store.resolve_artifact((harness.latest or {}).get("robot_state_ref"),
                                                 ("actor", "internal", "observer"))
        arms = json.loads(data).get("arms") or {}
    except Exception:
        return values
    for side in SIDES:
        gripper = (arms.get(side) or {}).get("gripper") or {}
        for key in ("goal_normalized", "command_normalized"):
            if isinstance(gripper.get(key), (int, float)) and not isinstance(gripper.get(key), bool):
                values[side] = float(gripper[key])
                break
    return values


def _closed_loop(harness, policy, settings, public, task_id, correlation, task_instruction=None, atom=False, wired=None,
                 motions=None, ends=None, holds=None):
    delegation_id = public["delegation_id"]
    # A call that sends an Atom Task (one short motion) is checked at its own cadence.
    every = (settings.atom_l1_monitor_every_chunks if wired is not None and wired.get("atom") is not None
             else settings.monitor_every_chunks)
    memory = getattr(settings, "atom_memory", "delegation") if atom else "delegation"
    # wall_oss.atom_level_updates = supervisor: the supervisor may replace the Atom Task (next_motion); each replacement
    # renews atom_key, which starts a new Atom atom in the policy client, and is logged and listed in the receipt.
    advance = atom_levels.advances(wired, getattr(settings, "atom_level_updates", "fixed"))
    current = dict(wired) if wired is not None else None
    atom_updates = [] if advance else None
    # wall_oss.atom_level_updates = gripper: ``motions`` lists the call's motion items ({left, right}, the first is
    # wired['atom']) and ``ends`` their declared end events ({left, right}: close / open / none). When every arm declared
    # close or open in the current item has made that transition (runtime/policy/gripper_events.py), the chunk is cut
    # after the last event row + settle rows and the next item starts (or the call ends after the last one).
    # ``holds`` (wall_oss.atom_l1_min_motions = 2): per item whether it is a hold item. A hold runs under the policy with
    # both arms told 'Keep still' for hold_steps executed steps, then advances (trigger hold_elapsed) or, as the last
    # item, ends the call (motions_done); a supervisor done verdict during a hold changes nothing, takeover ends the call.
    tracker, motion_index = None, 0
    hold_start, hold_log, hold_steps = None, None, None
    budget, replan = public["max_policy_steps"], settings.replan_steps
    chunk_ids, inferences, observer_chunks = [], [], []
    steps, steps_known, last_row = 0, True, None

    def start_motion():
        """Begin item ``motion_index``: its declared end events and, for a hold item, the hold record."""
        nonlocal hold_start
        tracker.begin(ends[motion_index], motion_index + 1)
        hold_start = None
        if hold_log is not None and holds[motion_index]:
            hold_start = steps
            hold_log.append(dict(motion=motion_index + 1, start_policy_step=steps, policy_steps=0, end=None,
                                 done_verdicts_ignored=0))

    if motions is not None and current is not None:
        atom_updates = []
        tracker = GripperTracker(_initial_grippers(harness))
        if holds is not None:
            hold_log, hold_steps = [], _hold_steps(settings)
        start_motion()
        settle = settings.atom_l1_event_settle_steps
    ik = dict(left=0, right=0)
    pending, stop, status = [], None, None
    final_observation = None
    supervisor = _supervisor(harness, settings)
    monitor = dict(mode=monitor_mode(settings), checks=0, errors=0, verdicts=dict(normal=0, done=0, takeover=0),
                   total_tokens=0, streak=0, last=None) if supervisor is not None else None
    start_head = _camera_bytes(harness, harness.latest, ("cam_head",)).get("cam_head") if supervisor else None
    # Head images at the call start and at every check: (policy steps, bytes); the last one is the previous check.
    head_history = [(0, start_head)] if start_head else []
    chunks_since_check = 0
    try:
        try:
            if memory == "delegation":
                policy.reset(task_id=task_id, context_key=("d" + digest(delegation_id)[:24]))
            else:
                policy.reset(task_id=task_id, context_key=("d" + digest(delegation_id)[:24]), memory=memory,
                             episode_key=episode_key(harness))
        except Exception as error:
            stop = _stop_from_bridge(error)
        if stop is None:
            try:
                pending = [harness.policy_observation()]
            except Exception as error:
                stop = ("policy_input_unavailable", str(error)[:500])
        while stop is None:
            if harness.episode_done.is_set():
                stop = ("episode_ended", None)
                break
            if harness.cancel.is_set() or not harness.accepting:
                stop = ("cancelled", "run_stopping")
                break
            remaining = budget - steps
            if remaining <= 0:
                stop = ("max_policy_steps", None)
                break
            native_remaining = harness.action_budget().get("native_steps_remaining")
            if native_remaining == 0:
                stop = ("native_budget_exhausted", None)
                break
            if harness.latest is None:
                stop = ("policy_input_unavailable", "current_observation_unavailable")
                break
            try:
                paths = [capture_path(item) for item in pending]
                if current is not None:
                    prediction = policy.infer(paths, public["instruction"], task_instruction, task_levels=current)
                elif atom:
                    prediction = policy.infer(paths, public["instruction"], task_instruction)
                else:
                    prediction = policy.infer(paths, public["instruction"])
            except Exception as error:
                stop = _stop_from_bridge(error)
                break
            finally:
                for item in pending:
                    discard_policy_capture(item)
                pending = []
            index = len(inferences)
            limit = min(replan, remaining)
            if hold_start is not None:
                # A hold item executes exactly its hold steps (fewer only when the call budget runs out first).
                limit = min(limit, hold_steps - (steps - hold_start))
            rows = prediction["actions"][:limit]
            event = None
            if tracker is not None:
                event = tracker.scan(prediction["actions"], len(rows), steps)
                if event is not None:
                    cut = min(event["row"] + settle + 1, len(rows))
                    tracker.follow(prediction["actions"], event["row"] + 1, cut, steps)
                    rows = rows[:cut]
                    event = dict(event, motion=motion_index + 1)
            inferences.append(dict(index=index, sim_frame=prediction.get("sim_frame"),
                chunk_length=prediction.get("chunk_length"), executed_rows=len(rows),
                inference_seconds=prediction.get("inference_seconds"),
                memory_frame_ids=prediction.get("memory_frame_ids"),
                **{key: prediction[key] for key in ("atom_index", "recent_frame_ids", "long_term_frames")
                   if key in prediction}, **({"gripper_event": event} if event is not None else {})))
            prediction_ref = harness.store.put_artifact(canonical(dict(delegation_id=delegation_id,
                inference_index=index, policy=policy_identity(settings), instruction=public["instruction"],
                prediction=prediction)).encode(), "policy_prediction", "application/json", "observer")
            action = dict(schema_version="0.1", **harness.identity, world_kind="observed", type="EEChunkAction",
                action_id=f"{delegation_id}-chunk-{index:03d}",
                based_on_observation_id=harness.latest["observation_id"], frame_id=FRAME_ID,
                pose_convention=EE_CHUNK_POSE_CONVENTION, actions=rows, timeout_s=settings.chunk_timeout_s,
                policy_capture=True, ik_failure_stop_steps=settings.ik_failure_stop_steps,
                policy_provenance=dict(prediction_ref=prediction_ref, delegation_id=delegation_id,
                                       inference_index=index, executed_rows=len(rows), generator=policy_identity(settings)["policy"]))
            sink = []
            result = harness.execute(action, correlation, policy_capture=sink)
            chunk_ids.append(action["action_id"])
            receipt = result["receipt"]
            executed = receipt.get("executed_native_steps")
            if type(executed) is int and executed >= 0:
                steps += executed
            elif receipt.get("status") != "rejected":
                steps_known = False
            if executed and executed > 0:
                last_row = rows[min(executed, len(rows)) - 1]
            for side, counts in (receipt.get("ee_chunk_ik") or {}).items():
                if side in ik and type(counts.get("failed_steps")) is int:
                    ik[side] += counts["failed_steps"]
            observer_chunks.append(dict(action_id=action["action_id"], status=receipt.get("status"),
                reason=receipt.get("reason"), executed_native_steps=executed,
                capture=[capture_summary(item) for item in sink]))
            if receipt.get("result_observation_id"):
                final_observation = receipt["result_observation_id"]
            pending = sink
            chunk_status = receipt.get("status")
            if execution_unconfirmed(receipt):
                stop, status = ("chunk_unknown", receipt.get("reason")), "unknown"
                break
            if harness.episode_done.is_set():
                stop = ("episode_ended", None)
                break
            if chunk_status != "completed":
                stop = (("safety_stop", receipt.get("reason")) if receipt.get("reason") == "ik_failure_stop"
                        else ("chunk_" + (chunk_status if chunk_status in ("rejected", "failed", "stopped") else "unknown"),
                              receipt.get("reason")))
                break
            chunks_since_check += 1
            if hold_start is not None and steps - hold_start >= hold_steps:
                held = steps - hold_start
                hold_log[-1].update(policy_steps=held, end="hold_elapsed")
                if motion_index + 1 >= len(motions):
                    stop = (MOTIONS_DONE, f"hold elapsed after {held} policy steps in the last motion "
                                          f"({motion_index + 1} of {len(motions)})")
                    break
                motion_index += 1
                start_motion()
                current = _atom_update(harness, public, current, None, steps, atom_updates, monitor, correlation,
                                       advance=dict(atom=motions[motion_index], motion=motion_index + 1,
                                                    trigger="hold_elapsed", hold_policy_steps=held,
                                                    **({"hold": True} if holds[motion_index] else {})))
                chunks_since_check = 0
            elif event is not None:
                if motion_index + 1 >= len(motions):
                    arms = ", ".join(f"{item['arm']} gripper {item['gripper']} at policy step {item['policy_step']}"
                                     for item in event["events"])
                    stop = (MOTIONS_DONE, f"{arms} in the last motion ({motion_index + 1} of {len(motions)})")
                    break
                motion_index += 1
                start_motion()
                # arm / gripper / event_policy_step: the event that completed the motion; arm_events: every required one.
                current = _atom_update(harness, public, current, None, steps, atom_updates, monitor, correlation,
                                       advance=dict(atom=motions[motion_index], motion=motion_index + 1, trigger="gripper_event",
                                                    arm=event["arm"], gripper=event["gripper"],
                                                    event_policy_step=event["policy_step"],
                                                    arm_events=[{key: item[key] for key in ("arm", "gripper", "policy_step")}
                                                                for item in event["events"]],
                                                    **({"hold": True} if hold_start is not None else {})))
                # The supervisor checks the new motion after its own cadence of chunks.
                chunks_since_check = 0
            if supervisor is not None and chunks_since_check >= every and steps < budget:
                chunks_since_check = 0
                fired = _supervise(harness, supervisor, settings, public, steps, head_history, monitor, correlation,
                                   instruction=(atom_levels.supervisor_instruction(
                                       current, "supervisor" if advance else "fixed") if current is not None else None),
                                   motions=atom_levels.atom_line(current["atom"]) if advance else None)
                proposal = monitor.pop("next_motion", None)
                if fired is not None and hold_start is not None and fired[0] == "monitor_done":
                    # A hold ends on its step count only; the done verdict is counted on the hold record.
                    hold_log[-1]["done_verdicts_ignored"] += 1
                    fired = None
                elif fired is not None and tracker is not None and fired[0] == "monitor_done" and motion_index + 1 < len(motions):
                    # The supervisor judged the current motion done: start the next one instead of ending the call.
                    motion_index += 1
                    start_motion()
                    current = _atom_update(harness, public, current, None, steps, atom_updates, monitor, correlation,
                                           advance=dict(atom=motions[motion_index], motion=motion_index + 1, trigger="supervisor_done",
                                                        supervisor_reason=(monitor.get("last") or {}).get("reason"),
                                                        **({"hold": True} if hold_start is not None else {})))
                    fired = None
                elif fired is not None:
                    stop = fired
                    break
                if proposal is not None:
                    current = _atom_update(harness, public, current, proposal, steps, atom_updates, monitor, correlation)
            if not sink:
                stop = ("policy_input_unavailable", "chunk_returned_no_policy_capture")
                break
    finally:
        for item in pending:
            discard_policy_capture(item)
    reason, detail = stop
    if status is None:
        status = ("finished" if reason in FINISHED_STOP_REASONS else
                  "stopped" if reason in ("safety_stop", "cancelled", "chunk_stopped") else
                  "unknown" if reason == "chunk_unknown" else
                  "rejected" if not chunk_ids else "failed")
    receipt = dict(delegation_id=delegation_id, status=status, stop_reason=reason, stop_detail=detail,
                   policy_steps_used=steps if steps_known else None, max_policy_steps=budget, replan_steps=replan,
                   inference_calls=len(inferences), chunk_action_ids=chunk_ids, instruction=public["instruction"],
                   instruction_source=public["instruction_source"], subtask_note=public["subtask_note"],
                   final_observation_id=final_observation, ik_failed_steps=ik, last_policy_action=_last_action(last_row))
    if monitor is not None:
        receipt["monitor"] = {key: value for key, value in monitor.items() if key != "streak"}
    if atom_updates is not None:
        receipt["atom_updates"] = atom_updates
    if tracker is not None:
        receipt["motions_given"], receipt["motion_reached"] = len(motions), motion_index + 1
        # The declared end events per motion, the required events that fired (motion, arm, gripper, policy_step) and the
        # transitions that ended nothing (reason other_direction / arm_none / after_arm_event).
        receipt["motion_ends"] = ends
        receipt["end_events"] = tracker.fired
        receipt["ignored_gripper_events"] = tracker.ignored
    if hold_log is not None:
        # wall_oss.atom_l1_min_motions = 2: hold items given and reached; each reached hold with its executed steps and
        # how it ended (hold_elapsed, or the stop reason of the call when it ended during the hold).
        if hold_log and hold_log[-1]["end"] is None:
            hold_log[-1].update(policy_steps=steps - hold_log[-1]["start_policy_step"], end=reason)
        receipt["holds_given"], receipt["holds_reached"] = sum(1 for hold in holds if hold), len(hold_log)
        receipt["holds"] = hold_log
    return receipt, dict(inferences=inferences, chunks=observer_chunks,
                         policy_client=getattr(policy, "metadata", None))


def monitor_mode(settings):
    """'gpt' when calls at this run's gate run under the camera supervisor, else 'none'."""
    return "gpt" if supervised(settings.gate) else "none"


def _supervisor(harness, settings):
    """The camera supervisor of this run, created once per harness; tests inject delegate_monitor."""
    if monitor_mode(settings) != "gpt":
        return None
    if getattr(harness, "delegate_monitor", None) is None:
        harness.delegate_monitor = GptProgressMonitor.from_settings(settings)
    return harness.delegate_monitor


def _camera_bytes(harness, observation, cameras=CAMERA_IDS):
    """Stored RGB bytes of the requested cameras of an observation bundle (missing cameras are skipped)."""
    out = {}
    for camera in (observation or {}).get("cameras") or []:
        if camera.get("camera_id") in cameras and camera.get("rgb_ref"):
            try:
                out[camera["camera_id"]] = harness.store.resolve_artifact(camera["rgb_ref"],
                                                                         ("actor", "internal", "observer"))[1]
            except Exception:
                continue
    return out


def _atom_update(harness, public, current, proposal, steps, atom_updates, monitor, correlation, advance=None):
    """Apply a supervisor's next_motion (verdict normal): the new Atom Task with a new atom_key, logged and listed in the
    receipt; a malformed, all-still or unchanged proposal is logged and ignored. Returns the task levels sent next.

    ``advance`` (wall_oss.atom_level_updates = gripper): the next item of the call's motion list, validated at admission,
    as dict(atom={left, right}, motion=1-based item, trigger='gripper_event'|'supervisor_done', ...details); it is applied
    the same way (new atom_key, logged event, receipt entry) with the details in the record."""
    if advance is not None:
        details = dict(advance)
        atom = details.pop("atom")
        key = (current.get("atom_key") or 0) + 1
        record = dict(policy_steps=steps, atom_key=key, atom_task=atom_levels.atom_line(atom), **details)
        atom_updates.append(record)
        harness.store.event("policy_delegation.atom_update", dict(delegation_id=public["delegation_id"], applied=True,
                                                                   atom=atom, **record), correlation,
                            source="policy_delegation")
        return dict(current, atom=atom, atom_key=key)
    try:
        atom = atom_levels.next_atom(current["atom"], proposal)
    except ValueError as error:
        harness.store.event("policy_delegation.atom_update", dict(delegation_id=public["delegation_id"],
            policy_steps=steps, applied=False, error=str(error), proposal=proposal), correlation,
            source="policy_delegation")
        return current
    key = (current.get("atom_key") or 0) + 1
    record = dict(policy_steps=steps, atom_key=key, atom_task=atom_levels.atom_line(atom),
                  supervisor_reason=(monitor.get("last") or {}).get("reason"))
    atom_updates.append(record)
    harness.store.event("policy_delegation.atom_update", dict(delegation_id=public["delegation_id"], applied=True,
                                                               atom=atom, **record), correlation, source="policy_delegation")
    return dict(current, atom=atom, atom_key=key)


def _supervise(harness, supervisor, settings, public, steps, head_history, monitor, correlation, instruction=None,
               motions=None):
    """One supervisor check after a chunk; returns (reason, detail) or None and appends the current head image to
    head_history (the start image, then one per check). ``instruction`` replaces the delegated instruction in the
    supervisor's question (atom_levels_v1: the level judged for done). ``motions`` (the current Atom Task line) also asks
    the supervisor for the next motions (wall_oss.atom_level_updates = supervisor); a proposal given with verdict
    normal is left in monitor['next_motion'] for the loop, any other is only logged."""
    images = _camera_bytes(harness, harness.latest)
    context = dict(task_instruction=(harness.latest or {}).get("task_instruction"),
                   instruction=instruction or public["instruction"],
                   note=public.get("subtask_note"), steps=steps)
    if motions is not None:
        context["addendum"] = atom_delegation_gate.supervisor_motions(motions)
    # The head camera at the call start and at up to SEQUENCE_HISTORY earlier checks, oldest first.
    shown = head_history[:1] + head_history[1:][-SEQUENCE_HISTORY:]
    if shown:
        images["history"] = [data for _, data in shown]
    context.update(budget=public["max_policy_steps"], history_steps=[step for step, _ in shown])
    if not any(name in images for name in CAMERA_IDS):
        result = dict(verdict=None, error="no_camera_images")
    else:
        try:
            result = supervisor.check(harness.actor_presentation.present(context), images)
        except Exception as error:  # a monitor never ends a call by failing
            result = dict(verdict=None, error=f"{type(error).__name__}: {error}"[:300])
    monitor["checks"] += 1
    usage = result.get("usage") or {}
    total = usage.get("total_tokens")
    if type(total) is int:
        monitor["total_tokens"] += total
    verdict = result.get("verdict")
    if verdict in monitor["verdicts"]:
        monitor["verdicts"][verdict] += 1
        monitor["streak"] = monitor["streak"] + 1 if verdict == "takeover" else 0
    else:
        monitor["errors"] += 1   # counted as normal
        monitor["streak"] = 0
    monitor["last"] = dict(policy_steps=steps, verdict=verdict, confidence=result.get("confidence"),
                           reason=result.get("reason"), error=result.get("error"))
    harness.store.event("policy_delegation.monitor", dict(delegation_id=public["delegation_id"], policy_steps=steps,
        verdict=verdict, confidence=result.get("confidence"), reason=result.get("reason"), error=result.get("error"),
        usage=usage or None, latency_s=result.get("latency_s"), attempts=result.get("attempts"),
        model=result.get("model"), takeover_streak=monitor["streak"], completed=result.get("completed"),
        history_steps=context.get("history_steps"), next_motion=result.get("next_motion")), correlation,
        source="policy_delegation")
    if motions is not None and verdict == "normal" and result.get("next_motion") is not None:
        monitor["next_motion"] = result["next_motion"]
    if images.get("cam_head"):
        head_history.append((steps, images["cam_head"]))
    if verdict == "done":
        return "monitor_done", f"supervisor at policy step {steps}: {result.get('reason') or 'subtask done'}"
    if verdict == "takeover" and monitor["streak"] >= settings.monitor_takeover_consecutive:
        return ("monitor_takeover", f"supervisor judged {monitor['streak']} checks in a row (last at policy step "
                                    f"{steps}) that the policy is not completing the instruction: "
                                    f"{result.get('reason') or ''}")
    return None


def delegation_response(runtime, args, correlation):
    """Tool handler: receipt first, then the final observation (images + measured state)."""
    result = runtime.policy_delegate(dict(args), correlation)
    content = [StructuredText(result, projection="owner_record")]
    response = ToolResponse(content, data=result, kind="delegation", data_projection="owner_record")
    observation_id = result["receipt"].get("final_observation_id")
    try:
        if observation_id:
            bundle = runtime.store.read("observation", observation_id)
            response.content += runtime.observation_content(bundle, correlation, structured=True)
    except Exception:
        return output_contract_error(response, 'robot_policy_delegate', 'action_feedback_unavailable', '/content')
    return response
