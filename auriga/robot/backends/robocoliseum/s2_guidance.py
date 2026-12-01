"""Generic Season II manipulation preferences (``robocoliseum.s2_manipulation_guidance``).

One developer-instruction paragraph appended to the RoboColiseum execution contract.
It names no task and no task-specific value; it covers generic manipulation topics
(re-orienting a held tool, unlabelled parts, releasing objects above a rim, holding
articulated parts open, wrist tilts during carries). Worded as preferences, like the
handoff policy, so a task that needs otherwise can deviate.
"""
from __future__ import annotations

_TEXT_V1 = ("Manipulation preferences (Season II; preferences, not rules): "
        "(1) Choose the wrist orientation needed for delivery or tool use before grasping, and keep it fixed while "
        "carrying; rotating the wrist with a held object, or with a slender tool held near one end, often makes it "
        "slip. Take a tool that stands in a rack by its upright handle and lift it straight out, so it stays in "
        "working orientation. "
        "(2) While one arm holds an articulated part pressed or open (pedal, lid, door, drawer, button), keep that "
        "arm in place until the stage that needs it has passed; spring- or gravity-loaded joints return when "
        "released. Recover a dropped object with the other arm. "
        "(3) To put an object into a container, measure the opening centre and rim height first, carry the object "
        "above that centre, lower it until it is inside the opening below the rim, then open the gripper and hold "
        "still briefly so that the object settles inside, all in one robot_action; dropping from above the rim can "
        "bounce out. "
        "(4) When the task or its step descriptions name a labelled or numbered part (a key, button, digit or "
        "letter), inspect the labels in a zoomed view and measure that part's position before contact, and record "
        "the chosen part and the evidence in the task plan. "
        "(5) After grasping, compare the measured gripper position with the commanded one: a gripper that reached "
        "its commanded closed position holds nothing between its fingers.")

# robocoliseum.s2_manipulation_guidance_version='v2': items 1 and 4 are unchanged; item 2 holds a pressed part only
# after a fresh view confirms it is open, item 3 confirms the hold before the carry, and item 5 judges a grasp only
# after the jaw has settled.
_TEXT_V2 = ("Manipulation preferences (Season II; preferences, not rules): "
           "(1) Choose the wrist orientation needed for delivery or tool use before grasping, and keep it fixed "
           "while carrying; rotating the wrist with a held object, or with a slender tool held near one end, often "
           "makes it slip. Take a tool that stands in a rack by its upright handle and lift it straight out, so it "
           "stays in working orientation. "
           "(2) While one arm holds an articulated part pressed or open (pedal, lid, door, drawer, button), keep "
           "that arm in place until the stage that needs it has passed; spring- or gravity-loaded joints return "
           "when released. Keep that arm in place only after a fresh view confirms the part is open (lid visibly "
           "raised, drawer out); if the pressing motion ended with a large tracking residual, it was blocked: "
           "re-approach and press again before holding. Recover a dropped object with the other arm. "
           "(3) To put an object into a container: grasp and lift, then confirm the hold in a fresh view; then "
           "measure the opening centre and rim height, carry the object above that centre, lower it until it is "
           "inside the opening below the rim, open the gripper and hold still briefly so that the object settles "
           "inside. The carry, lower and release may be one robot_action, but the grasp check comes first. "
           "(4) When the task or its step descriptions name a labelled or numbered part (a key, button, digit or "
           "letter), inspect the labels in a zoomed view and measure that part's position before contact, and "
           "record the chosen part and the evidence in the task plan. "
           "(5) Judge a grasp only after the gripper has settled: a closing gripper needs about 60 rows, so hold "
           "the close long enough before reading it. A gripper that settled at its commanded closed position holds "
           "nothing. For thin or flat objects (coin, straw, card), a near-closed reading is ambiguous; confirm the "
           "hold with a fresh view of the object lifted clear before carrying it.")
# robocoliseum.s2_manipulation_guidance_version='v3': v2 plus item 6 for hang and insert goals.
_TEXT_V3 = (_TEXT_V2 + " (6) For hang and insert goals, grasp so that the feature that must engage (a handle, hook, "
           "loop, plug tip or open end) stays free of the fingers, and choose the grasp yaw from the final pose so "
           "the carry needs little wrist rotation.")
TEXTS = {"v1": _TEXT_V1, "v2": _TEXT_V2, "v3": _TEXT_V3}


def instructions(version="v1"):
    """The paragraph of ``robocoliseum.s2_manipulation_guidance_version`` (TEXTS)."""
    return TEXTS[version]
