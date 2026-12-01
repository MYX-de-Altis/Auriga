"""The relay's own CoRobot replies: hold rows and terminal replies, never an error envelope.

These are used only when the episode's Auriga process cannot answer a request in time
or at all (startup, a refused robot, a dead or stalled process). Shapes follow
``challenge-route-inference`` ``references/protocol.md``:

- hold (section 4): one ``JOINT_ABS`` row per arm holding the measured joints, and per
  effector the last effector row the episode itself sent (else the measured values;
  holding the measured opening of a held object would release the squeeze). No waist,
  head or wheels channel, so Rubik and fixed-base runtimes accept it.
  ``need_depth: true`` keeps the main Isaac client's depth on for the next request.
- hold-only (``hosted_hold_only`` in a robot's profile, :func:`.episode.hold_only_profiles`): the same hold
  repeated over ``hosted_hold_rows`` rows, the agent's whole answer for every frame of such a session (pinned to the
  episode's first frame by the session, :func:`arm_distance` decides a re-anchor).
- terminal (section 6): main Isaac accepts only the agent2act no-action termination
  (``protocol_version`` 1, no action channel keys); native Newton and MuJoCo Rubik accept
  a terminal-only ``{episode_done: true}``; libuipc requires actions, so it gets a hold.
"""
from __future__ import annotations

import math

import msgpack

TERMINAL_ONLY_RUNTIMES = ("newton", "mujoco")


def _vector(value):
    if not isinstance(value, (list, tuple)) or not value:
        return None
    if not all(type(item) in (int, float) and math.isfinite(item) for item in value):
        return None
    return [float(item) for item in value]


def _last_effector(reply, side, width):
    result = reply.get("result") if isinstance(reply, dict) else None
    rows = result.get(side + "_effector") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not rows:
        return None
    row = _vector(rows[-1])
    return row if row is not None and len(row) == width else None


def hold(request, *, arm_dof=None, effector_width=None, last_reply=None, rows=1):
    """A hold reply for ``request`` (a decoded CoRobot request), or None without a usable state.

    ``rows`` (int, default 1): how many identical rows each channel carries; the hold-only policy
    (``hold_only``) sends a long chunk so the simulator advances many physics steps per request."""
    if type(rows) is not int or rows < 1:
        raise ValueError("hold_rows_must_be_a_positive_integer")
    params = request.get("params") if isinstance(request, dict) else None
    states = params.get("states") if isinstance(params, dict) else None
    if not isinstance(states, dict):
        return None
    arms, grippers = _vector(states.get("arm_joint_states")), _vector(states.get("gripper_states"))
    if arms is None or grippers is None or len(arms) % 2 or len(grippers) % 2:
        return None
    dof = arm_dof or len(arms) // 2
    width = effector_width or len(grippers) // 2
    if len(arms) != 2 * dof or len(grippers) != 2 * width:
        return None
    result = {"left_arm": {"kind": "JOINT_ABS", "values": [list(arms[:dof]) for _ in range(rows)]},
              "right_arm": {"kind": "JOINT_ABS", "values": [list(arms[dof:]) for _ in range(rows)]}}
    for index, side in enumerate(("left", "right")):
        row = _last_effector(last_reply, side, width) or grippers[index * width:(index + 1) * width]
        result[side + "_effector"] = [list(row) for _ in range(rows)]
    result["need_depth"] = True
    return {"result": result}


def arm_distance(first, second):
    """Max absolute joint difference (rad) between the arm rows of two hold replies, or None if they differ in shape."""
    total = 0.
    for side in ("left_arm", "right_arm"):
        rows = [reply["result"][side]["values"][0] for reply in (first, second)]
        if len(rows[0]) != len(rows[1]):
            return None
        total = max([total] + [abs(a - b) for a, b in zip(*rows)])
    return total


def termination(reason):
    """The main Isaac agent2act no-action termination (no action channel keys at all)."""
    return {"result": {"episode_done": True, "agent2act": {
        "protocol_version": 1, "status": "planning_exhausted", "termination_reason": "no_valid_hold",
        "action_issued": False, "episode_terminal": True, "error": str(reason) or "hosted_policy_unavailable"}}}


def terminal(request, runtime, reason, **dims):
    """End the episode without actions where the runtime allows it; libuipc gets a hold instead."""
    if runtime in TERMINAL_ONLY_RUNTIMES:
        return {"result": {"episode_done": True}}
    if runtime == "libuipc":
        return hold(request, **dims) or termination(reason)
    return termination(reason)


def pack(reply):
    return msgpack.packb(reply, use_bin_type=True)


TERMINATION_BYTES = pack(termination("hosted_request_unreadable"))
