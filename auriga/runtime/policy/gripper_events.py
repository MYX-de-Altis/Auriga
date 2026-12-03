"""Gripper events on StellarVLA-Atom's predicted rows (wall_oss.atom_level_updates = gripper, gate atom_l1_v1).

Atom's Atom Task (L1) labels were cut per arm where that arm's gripper closes or opens, and the label text switched at
that frame. A call that carries several motions of one step therefore switches to the next motion when the grippers of
the current motion have made the changes the actor declared for it, before the policy continues under the old text.

Each motion declares per arm the change that ends that arm's part (``left_arm_ends_on`` / ``right_arm_ends_on``:
``close``, ``open`` or ``none``). An event is a transition INTO the declared state; a gripper already in that state at
the motion start has to leave it first. Transitions in the other direction, transitions of an arm declared ``none`` and
further transitions of an arm whose event has fired do not end the motion; the state still follows them and they are
listed as ignored events. The motion ends with the last required event (every arm declared ``close`` or ``open`` has
had its event); a motion without a required event never ends here.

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


# Declared end event of an arm (wall_oss.atom_level_updates = gripper) -> the state its transition enters.
TARGETS = dict(close="closed", open="open")


class GripperTracker:
    """Per-arm open/closed state followed over the rows a call executes. ``begin`` sets the declared end events of the
    current motion; ``scan`` returns the event that completes them."""

    def __init__(self, initial=None):
        initial = initial or {}
        self.state = {side: classify(initial.get(side)) for side in SIDES}
        # events: the current motion's required events; fired: those of every motion; ignored: all other transitions.
        self.targets, self.events, self.fired, self.ignored, self.motion = {}, [], [], [], 0

    def begin(self, ends, motion):
        """Start motion ``motion`` (1-based) with ``ends`` {left, right}: 'close' | 'open' | 'none' per arm."""
        self.targets = {side: TARGETS[ends[side]] for side in SIDES if ends.get(side) in TARGETS}
        self.events, self.motion = [], motion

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

    def _note(self, side, new, step):
        """Record a transition of ``side`` into ``new`` at policy step ``step``; True when it is the last required event
        of the motion."""
        entry = dict(motion=self.motion, arm=side, gripper="closed" if new == "closed" else "opened", policy_step=step)
        had = any(event["arm"] == side for event in self.events)
        if self.targets.get(side) == new and not had:
            self.events.append(entry)
            self.fired.append(entry)
            return len(self.events) == len(self.targets)
        self.ignored.append(dict(entry, reason=("arm_none" if side not in self.targets else
                                                "after_arm_event" if had else "other_direction")))
        return False

    def _advance(self, rows, index, offset):
        done = False
        for side in SIDES:
            new = self._step(rows, index, side)
            if new is not None:
                self.state[side] = new
                done = self._note(side, new, offset + index) or done
        return done

    def scan(self, rows, limit, offset=0):
        """Follow ``rows[:limit]`` (the rows that will be executed; row 0 is policy step ``offset``) and return the event
        that completes the current motion: dict(row, arm, gripper, policy_step, events=[the motion's required events]),
        or None. The state stops at that row; ``follow`` continues it over the rows still executed."""
        for index in range(min(limit, len(rows))):
            if self._advance(rows, index, offset):
                last = self.events[-1]
                return dict(row=index, arm=last["arm"], gripper=last["gripper"], policy_step=last["policy_step"],
                            events=[dict(event) for event in self.events])
        return None

    def follow(self, rows, start, stop, offset=0):
        """Update the state over ``rows[start:stop]`` (executed rows after the completing event); their transitions are
        listed as ignored."""
        for index in range(start, min(stop, len(rows))):
            self._advance(rows, index, offset)
