"""Model-visible dispatch rules for ``robocoliseum.chunk_dispatch`` (RoboColiseum 2.0 Season II).

One chunk = one policy dispatch: the dispatch paragraph, its keepalive notice and the physics note.
"""
from __future__ import annotations


# robocoliseum.keepalive_notice_version: the last clause of the keepalive notice. 'v1' prefers direct mode
# for any routine motion; 'v2' keeps direct mode for free-space transit and asks for a look before closing and
# before large wrist or joint motions near the table or the target.
KEEPALIVE_CLAUSES = {
    "v1": ("decide the next motion promptly, inspect with read-only tools within that interval, and for a routine "
           "motion prefer robot_action mode='direct' (the same preview checks, then execution in one call) over a "
           "separate preview turn."),
    "v2": ("decide the next motion promptly and inspect with read-only tools within that interval. For free-space "
           "transit that stays well clear of the table and objects, prefer robot_action mode='direct' (the same "
           "preview checks, then execution in one call) over a separate preview turn. Near contact, use separate "
           "actions with a look in between: end the approach at the pre-grasp pose, check it in a fresh view, then "
           "close and lift. Do not run a large wrist rotation or a large joint motion within about 10 cm of the "
           "tabletop or the target without first inspecting the previewed pose."),
}


# robocoliseum.inference_physics_note: whether the hosted evaluation pauses physics is unknown.
PHYSICS_NOTE = ("Physics while you think: the simulator may keep running while this policy computes its next "
                "reply (the local simulator does not pause physics during inference; whether the hosted "
                "evaluation does is unknown), and keepalive holds advance native steps. End every chunk in a "
                "pose that is safe to hold indefinitely: not pouring, not pressing against anything, nothing "
                "balanced or half released.")


def physics_note():
    """The inference_physics_note sentence."""
    return PHYSICS_NOTE


def instructions(keepalive_hold_s=0., keepalive_version="v1"):
    """One developer-instruction paragraph.

    ``keepalive_hold_s`` > 0 (``robocoliseum.keepalive_notice`` with ``keepalive_hold_s``) adds the
    keepalive deadline; 0 keeps the paragraph byte-identical. ``keepalive_version``
    (``robocoliseum.keepalive_notice_version``) picks the notice's last clause from ``KEEPALIVE_CLAUSES``."""
    text = ("Dispatch budget (chunk dispatch is on): every robot_action or robot_wait is sent to the simulator as one "
            "chunk and costs one policy dispatch, whatever its row count (at most 256 rows); settling rows that are "
            "still needed after the route cost one more. An idle native request that receives a keepalive hold row "
            "also costs one. Each receipt reports dispatches_used. Tracking is checked only after the whole chunk "
            "has run, so a chunk cannot stop early and gripper_until_still is unavailable."
            + " Plan whole motions as one robot_action with several "
            "stages instead of many short actions, and avoid exploratory or corrective motions that a perception "
            "check could replace.")
    if keepalive_hold_s:
        text += (f" The simulator's native request waits for this policy's reply: when no robot_action or robot_wait "
                 f"reaches it within about {keepalive_hold_s:g} s of the previous reply, a one-row keepalive hold is "
                 "sent and costs one dispatch, and every further such interval costs another. Thinking and "
                 "inspection time between motions therefore spends dispatches: " + KEEPALIVE_CLAUSES[keepalive_version])
    return text
