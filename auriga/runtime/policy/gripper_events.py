"""Gripper events on StellarVLA-Atom's predicted rows (wall_oss.atom_level_updates = gripper, gate atom_l1_v1).

Atom's Atom Task (L1) labels were cut per arm where that arm's gripper closes or opens, and the label text switched at
that frame. A call that carries several motions of one step therefore switches to the next motion when the grippers of
the current motion have made and settled the changes the actor declared for it, before the policy continues under the
old text.

Each motion declares per arm the change that ends that arm's part (``left_arm_ends_on`` / ``right_arm_ends_on``:
``close``, ``open`` or ``none``). An event is a transition INTO the declared state; a gripper already in that state at
the motion start has to leave it first. Transitions in the other direction, transitions of an arm declared ``none`` and
further transitions of an arm whose event has fired do not end the motion; the state still follows them and they are
listed as ignored events. The motion ends once every arm declared ``close`` or ``open`` has completed both phases
below; a motion without a required event never ends here.

Two-phase transition + velocity-plateau settlement:

* Phase 1 (trigger): the commanded gripper (``<side>_ee_joint_state[0]``, ~1.0 open, falling towards 0 when closing)
  enters the target side of the hysteresis band — at most ``CLOSED_AT_MOST`` (0.80) for ``close``, at least
  ``OPEN_AT_LEAST`` (0.90) for ``open`` — and persists for ``PERSIST_ROWS`` (3) consecutive predicted rows (or up to
  the end of the predicted chunk when fewer rows remain).
* Phase 2 (settle): instead of cutting at a fixed 2 rows post-trigger (which cuts mid-close on thin objects whose ramp
  continues down to 0.05-0.35), execution continues until every required arm's commanded velocity plateaus
  (``|g[t] - g[t-1]| <= PLATEAU_EPS`` 0.015 for ``PLATEAU_ROWS`` 3 consecutive rows) OR ``max_close_settle_rows`` (10)
  / ``max_open_settle_rows`` (6) rows have elapsed post-trigger. If a required arm triggers near the end of the chunk
  and is still moving at ``limit - 1``, the full chunk is executed and settlement continues on the next replan chunk.
* On ``close``, the delegation loop also verifies post-chunk physical ``robot_state`` jaw aperture (when exposed by the
  backend) before auto-advancing to the next motion (e.g. ``Place``).
"""

SIDES = ("left", "right")
CLOSED_AT_MOST = 0.8
OPEN_AT_LEAST = 0.9
INITIAL_SPLIT = 0.85
PERSIST_ROWS = 3

PLATEAU_EPS = 0.015
PLATEAU_ROWS = 3
MAX_CLOSE_SETTLE_ROWS = 10
MAX_OPEN_SETTLE_ROWS = 6

# ARX X5 total jaw opening in metres (sum of both finger joints).
ARX_MAX_OPENING_M = 0.088807166
PHYSICAL_VELOCITY_MAX_M_S = 0.02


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


def measured_gripper_state(robot_state, side):
    """Extract ``(aperture_normalized, max_jaw_speed_m_s)`` for ``side`` from a ``robot_state`` dict.

    Returns ``(None, None)`` when the backend does not expose measured jaw opening.
    """
    arms = (robot_state or {}).get("arms") or {}
    gripper = (arms.get(side) or {}).get("gripper") or {}
    aperture = None
    raw_norm = gripper.get("measured_normalized")
    if isinstance(raw_norm, (int, float)) and not isinstance(raw_norm, bool):
        aperture = float(raw_norm)
    elif isinstance(gripper.get("opening_m"), (int, float)) and not isinstance(gripper.get("opening_m"), bool):
        aperture = float(gripper["opening_m"]) / ARX_MAX_OPENING_M
    else:
        pos = gripper.get("position_m")
        if isinstance(pos, (list, tuple)) and pos and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in pos
        ):
            aperture = sum(abs(float(x)) for x in pos) / ARX_MAX_OPENING_M
    speed = None
    vel = gripper.get("velocity_m_s")
    if isinstance(vel, (list, tuple)) and vel and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in vel
    ):
        speed = max(abs(float(x)) for x in vel)
    elif isinstance(vel, (int, float)) and not isinstance(vel, bool):
        speed = abs(float(vel))
    return aperture, speed


def verify_physical_close(robot_state, arm_events):
    """Verify post-chunk physical ``robot_state`` confirms every closed arm has physically closed & stopped.

    Returns ``(confirmed: bool, details: dict)``. When the backend exposes neither ``measured_normalized`` nor
    ``position_m`` for an arm, that arm is treated as unmeasured (confirmed=True) so minimal test fixtures pass.
    """
    details = {}
    confirmed = True
    for item in arm_events:
        if item.get("gripper") != "closed":
            continue
        side = item["arm"]
        aperture, speed = measured_gripper_state(robot_state, side)
        arm_info = dict(aperture_normalized=aperture, speed_m_s=speed)
        if aperture is not None and aperture > CLOSED_AT_MOST:
            arm_info["reason"] = "jaw_still_open"
            confirmed = False
        elif speed is not None and speed > PHYSICAL_VELOCITY_MAX_M_S:
            arm_info["reason"] = "jaw_still_moving"
            confirmed = False
        details[side] = arm_info
    return confirmed, details


# Declared end event of an arm (wall_oss.atom_level_updates = gripper) -> the state its transition enters.
TARGETS = dict(close="closed", open="open")


class GripperTracker:
    """Per-arm open/closed state followed over the rows a call executes with two-phase velocity-plateau settlement.

    ``begin`` sets the declared end events of the current motion; ``scan`` returns the settled event dict once every
    required arm has transitioned and reached velocity plateau (or ``max_*_settle_rows``), or ``None`` if still
    pending (including when a trigger fired near the chunk boundary and must settle on the next replan chunk).
    """

    def __init__(
        self,
        initial=None,
        *,
        max_close_settle_rows=MAX_CLOSE_SETTLE_ROWS,
        max_open_settle_rows=MAX_OPEN_SETTLE_ROWS,
        plateau_eps=PLATEAU_EPS,
        plateau_rows=PLATEAU_ROWS,
    ):
        initial = initial or {}
        self.state = {side: classify(initial.get(side)) for side in SIDES}
        self.max_close_settle_rows = int(max_close_settle_rows)
        self.max_open_settle_rows = int(max_open_settle_rows)
        self.plateau_eps = float(plateau_eps)
        self.plateau_rows = int(plateau_rows)
        # events: the current motion's required events; fired: those of every motion; ignored: all other transitions.
        self.targets, self.events, self.fired, self.ignored, self.motion = {}, [], [], [], 0
        self.pending_settlement = None

    def begin(self, ends, motion):
        """Start motion ``motion`` (1-based) with ``ends`` {left, right}: 'close' | 'open' | 'none' per arm."""
        self.targets = {side: TARGETS[ends[side]] for side in SIDES if ends.get(side) in TARGETS}
        self.events, self.motion = [], motion
        self.pending_settlement = None

    def _max_settle_rows(self):
        if any(target == "closed" for target in self.targets.values()):
            return self.max_close_settle_rows
        return self.max_open_settle_rows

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

    def _settle_step(self, row, pending):
        """Advance Phase 2 settlement by one row. Returns 'plateau', 'max_settle', or None."""
        pending["post_trigger_rows"] += 1
        for side in pending["watched_arms"]:
            value = _command(row, side)
            prev = pending["prev_value"].get(side)
            if value is not None and prev is not None and abs(value - prev) <= self.plateau_eps:
                pending["plateau_streak"][side] += 1
            else:
                pending["plateau_streak"][side] = 0
            if value is not None:
                pending["prev_value"][side] = value
        if all(pending["plateau_streak"][side] >= self.plateau_rows for side in pending["watched_arms"]):
            return "plateau"
        if pending["post_trigger_rows"] >= pending["max_settle_rows"]:
            return "max_settle"
        return None

    @staticmethod
    def _build_event(pending, settled_row, settled_by, offset):
        reason = ("next_chunk_" + settled_by) if pending["crossed_chunk"] else settled_by
        return dict(
            row=settled_row if pending["crossed_chunk"] else pending["trigger_row"],
            trigger_row=None if pending["crossed_chunk"] else pending["trigger_row"],
            settled_row=settled_row,
            arm=pending["arm"],
            gripper=pending["gripper"],
            policy_step=pending["trigger_policy_step"],
            settled_policy_step=offset + settled_row,
            settled_by=reason,
            gripper_at_settle={side: pending["prev_value"].get(side) for side in pending["watched_arms"]},
            events=[dict(event) for event in pending["events"]],
        )

    def defer_close_confirmation(self, event):
        """Re-arm settlement on the next chunk when post-chunk physical ``robot_state`` did not confirm closure."""
        watched = [item["arm"] for item in event["events"]] or list(self.targets.keys())
        self.pending_settlement = dict(
            trigger_row=None,
            trigger_policy_step=event["policy_step"],
            arm=event["arm"],
            gripper=event["gripper"],
            events=[dict(item) for item in event["events"]],
            watched_arms=watched,
            post_trigger_rows=0,
            max_settle_rows=self._max_settle_rows(),
            plateau_streak={side: 0 for side in watched},
            prev_value={},
            crossed_chunk=True,
            awaiting_physical_close=True,
        )

    def scan(self, rows, limit, offset=0):
        """Follow ``rows[:limit]`` (the rows that will be executed; row 0 is policy step ``offset``) and return the
        settled event completing the current motion, or ``None`` if not yet triggered or still settling.

        When a required gripper transition fires near ``limit - 1`` and has not yet plateaued, ``scan`` keeps
        ``pending_settlement`` active and returns ``None`` so the full ``limit`` chunk executes instead of cutting
        mid-close; the next chunk's ``scan`` continues settlement from row 0.
        """
        n = min(limit, len(rows))
        if n <= 0:
            return None
        if self.pending_settlement is not None:
            pending = self.pending_settlement
            if pending.pop("awaiting_physical_close", False):
                pending["post_trigger_rows"] = 0
                pending["plateau_streak"] = {side: 0 for side in pending["watched_arms"]}
                pending["prev_value"] = {side: _command(rows[0], side) for side in pending["watched_arms"]}
                self._advance(rows, 0, offset)
                if pending["max_settle_rows"] <= 0:
                    self.pending_settlement = None
                    return self._build_event(pending, 0, "max_settle", offset)
                start_index = 1
            else:
                start_index = 0
            for index in range(start_index, n):
                self._advance(rows, index, offset)
                settled_by = self._settle_step(rows[index], pending)
                if settled_by is not None:
                    self.pending_settlement = None
                    return self._build_event(pending, index, settled_by, offset)
            pending["crossed_chunk"] = True
            return None

        for index in range(n):
            if self._advance(rows, index, offset):
                last = self.events[-1]
                watched = list(self.targets.keys())
                max_settle = self._max_settle_rows()
                pending = dict(
                    trigger_row=index,
                    trigger_policy_step=last["policy_step"],
                    arm=last["arm"],
                    gripper=last["gripper"],
                    events=[dict(event) for event in self.events],
                    watched_arms=watched,
                    post_trigger_rows=0,
                    max_settle_rows=max_settle,
                    plateau_streak={side: 0 for side in watched},
                    prev_value={side: _command(rows[index], side) for side in watched},
                    crossed_chunk=False,
                )
                if max_settle <= 0:
                    return self._build_event(pending, index, "max_settle", offset)
                for t in range(index + 1, n):
                    self._advance(rows, t, offset)
                    settled_by = self._settle_step(rows[t], pending)
                    if settled_by is not None:
                        return self._build_event(pending, t, settled_by, offset)
                pending["crossed_chunk"] = True
                self.pending_settlement = pending
                return None
        return None

    def follow(self, rows, start, stop, offset=0):
        """Update the state over ``rows[start:stop]`` (executed rows after a completing event); their transitions are
        listed as ignored."""
        for index in range(start, min(stop, len(rows))):
            self._advance(rows, index, offset)
