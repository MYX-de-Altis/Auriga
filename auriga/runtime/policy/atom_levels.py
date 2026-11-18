"""StellarVLA-Atom task levels chosen by the actor (wall_oss.instruction_levels = model_choice, gate atom_levels_v1).

The actor's optional ``sub_task`` (L2) and ``left_arm_motion`` / ``right_arm_motion`` (L1) travel to the policy client
together with the episode's native task instruction (L3, required non-empty by the Atom server). ``render`` reproduces
Atom's own prompt lines (``wall_x.model.core.atom_memory.task_block``) so the receipt shows exactly what the policy read;
the wire check against the real server code compares the two.
"""

STILL = "Keep still"
FIELDS = ("sub_task", "left_arm_motion", "right_arm_motion")
MAX_CHARS = 300


def _clause(text):
    return text.strip().rstrip(".").strip()


def _is_still(text):
    return text is not None and _clause(text).casefold() == STILL.casefold()


def normalize(args, present=lambda text: text):
    """The three optional level texts of a call (stripped; None when absent). ``present`` is the actor-text scrubber."""
    levels = {}
    for name in FIELDS:
        value = args.get(name)
        if value is None:
            levels[name] = None
            continue
        if not isinstance(value, str):
            raise ValueError(f"invalid_{name}: expected a string")
        value = present(value).strip()
        if not value or not _clause(value):
            raise ValueError(f"invalid_{name}: empty after trimming")
        if len(value) > MAX_CHARS:
            raise ValueError(f"invalid_{name}: at most {MAX_CHARS} characters")
        levels[name] = value
    return levels


def has_atom(levels):
    return bool(levels) and (levels.get("left_arm_motion") is not None or levels.get("right_arm_motion") is not None)


def wire(global_task, levels):
    """What the policy client sends: L3 text, L2 text or None, L1 {left, right} (None = Keep still) or None."""
    if not isinstance(global_task, str) or not global_task.strip():
        raise ValueError("atom_requires_nonempty_global_task")
    atom = None
    if has_atom(levels):
        atom = {side: (None if _is_still(levels.get(f"{side}_arm_motion")) else levels.get(f"{side}_arm_motion"))
                for side in ("left", "right")}
    return dict(global_task=global_task.strip(), sub_task=levels.get("sub_task"), atom=atom)


def atom_line(atom):
    return f"Left arm: {_clause(atom.get('left') or STILL)}; right arm: {_clause(atom.get('right') or STILL)}."


def render(wired):
    """The task block the Atom prompt contains for ``wire(...)`` (Global Task / Sub Task / Atom Task lines)."""
    lines = ["Global Task: " + wired["global_task"]]
    if wired.get("sub_task"):
        lines.append("Sub Task: " + _clause(wired["sub_task"]) + ".")
    if wired.get("atom") is not None:
        lines.append("Atom Task: " + atom_line(wired["atom"]))
    return "\n".join(lines)


def supervisor_instruction(wired):
    """The most specific level sent: the supervisor judges whether that is done."""
    if wired.get("atom") is not None:
        text = "Arm motions: " + atom_line(wired["atom"])
        if wired.get("sub_task"):
            text += f" (within the step: {_clause(wired['sub_task'])}.)"
        return text
    if wired.get("sub_task"):
        return _clause(wired["sub_task"]) + "."
    return wired["global_task"]
