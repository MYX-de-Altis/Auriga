"""Gripper events on StellarVLA-Atom's predicted rows (wall_oss.atom_level_updates = gripper, gate atom_l1_v1).

Atom's Atom Task (L1) labels were cut per arm where that arm's gripper closes or opens, and the label text switched at
that frame. A call that carries several motions of one step therefore switches to the next motion when a gripper named
in the current motion changes state, before the policy continues under the old text.

The signal is the commanded gripper of each predicted row (``<side>_ee_joint_state[0]``, the same value the receipt
reports as ``last_policy_action.gripper_command``): about 1.0 when open, falling towards 0 when closing; a closed
gripper stays wherever the predicted command levels off. Measured on the 250 stored predictions (32 rows each, 16,000
values over both arms) of the 76 calls of batch auriga-753d795-atomref-l3l2l1-suited-gpt62sol-10x5 (same weights):
values from -0.002 to 1.012, 67 % within [0.975, 1.025); plateaus of 6 or more rows lie at 1.0 (open; a few short
dips to 0.88-0.93), at 0.0-0.4 and at 0.5-0.77 (closed); a close falls by about 0.11 per row, 5 rows from the last
value >= 0.9 to the first <= 0.5 (median; 75 % within 8). Hence:

* closed when the command is at most ``CLOSED_AT_MOST`` (0.8, above every measured closed plateau), open when it is at
  least ``OPEN_AT_LEAST`` (0.9); between the two the state does not change (hysteresis);
* a change counts only when the new side of the band holds for ``PERSIST_ROWS`` (3) consecutive predicted rows, or up
  to the end of the predicted chunk when fewer rows remain, so a single-row excursion never fires;
* the state at the call start comes from the current observation's commanded gripper (``goal_normalized``), split at
  the middle of the band (``INITIAL_SPLIT``); without it, from the first predicted row.

The event row is the first row of that run. The loop executes the chunk up to the event row plus
``wall_oss.atom_l1_event_settle_steps`` rows (default 2: exactly the rows that confirmed the event), then switches to
the next motion (runtime/policy/delegation.py).
"""

SIDES = ("left", "right")
CLOSED_AT_MOST = 0.8
OPEN_AT_LEAST = 0.9
INITIAL_SPLIT = 0.85
PERSIST_ROWS = 3


def _command(row, side):
    try:
        value = row[side + "_ee_joint_state"][0]
    except (KeyError, IndexError, TypeError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def classify(value):
    """'open' or 'closed' for a single command value (start of a call), None when unknown."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return "open" if value >= INITIAL_SPLIT else "closed"


def _beyond(state, value):
    """Whether ``value`` lies on the far side of the band from ``state``."""
    if value is None:
        return False
    return value <= CLOSED_AT_MOST if state == "open" else value >= OPEN_AT_LEAST


class GripperTracker:
    """Per-arm open/closed state followed over the rows a call executes; ``scan`` finds the first event of a named arm."""

    def __init__(self, initial=None):
        initial = initial or {}
        self.state = {side: classify(initial.get(side)) for side in SIDES}

    def _step(self, rows, index, side):
        """The new state when a persisted change starts at ``rows[index]`` for ``side``, else None."""
        value = _command(rows[index], side)
        state = self.state[side]
        if state is None:
            self.state[side] = classify(value)
            return None
        if not _beyond(state, value):
            return None
        window = rows[index:index + PERSIST_ROWS]
        if all(_beyond(state, _command(row, side)) for row in window):
            return "closed" if state == "open" else "open"
        return None

    def scan(self, rows, sides, limit):
        """The first gripper event of an arm in ``sides`` that starts within ``rows[:limit]``: dict(row, arm, gripper)
        with gripper 'closed' or 'opened'. Changes of the other arms before it update their state silently. Without an
        event the state follows ``rows[:limit]`` (the rows that will be executed)."""
        for index in range(min(limit, len(rows))):
            for side in SIDES:
                new = self._step(rows, index, side)
                if new is None:
                    continue
                self.state[side] = new
                if side in sides:
                    return dict(row=index, arm=side, gripper="closed" if new == "closed" else "opened")
        return None

    def follow(self, rows, start, stop):
        """Update the state over ``rows[start:stop]`` (executed rows after an event) without reporting events."""
        for index in range(start, min(stop, len(rows))):
            for side in SIDES:
                new = self._step(rows, index, side)
                if new is not None:
                    self.state[side] = new
