"""Stage receipts of the development condition's executor switches, for a fixture recorded once and compared since.

robocasa.speed_control, robocasa.step_economy and robocasa.carry_safety change what the native stage executor does;
robocasa.stage_step_receipts and robocasa.preview_step_estimates add step counts and estimates to its receipts. These
scenarios run the real MotionExecutor and StageRunner with all five on, as the worker of configs/robocasa-dev.json
sets them, over the CPU stand-ins of the other stage tests: the point-mass world of test_robocasa_step_receipts, the
carrying base of robocasa_motion_sim with scripted finger openings, and the scripted executor of test_robocasa_stages.
Each scenario records its execute or preview result, the native steps it ran and the gripper commands it sent.

    PYTHONPATH=.:tests python tests/robocasa_dev_receipts.py --out tests/fixtures/robocasa_dev_stage_receipts.json

regenerates the fixture; a change to it must be deliberate (test_robocasa_stages compares it).
"""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np

from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa.stages import StageRunner
from robocasa_motion_sim import SimBase, sim_executor
from test_robocasa_stages import _FakeExecutor, _PreviewKinematics
from test_robocasa_step_receipts import PointWorld, point_executor

FIXTURE = Path(__file__).with_name("fixtures") / "robocasa_dev_stage_receipts.json"
SWITCHES = dict(speed_control=True, step_economy=True, carry_safety=True)
GRASP = 0.05
CLOSE = [0.078, 0.06, GRASP, GRASP, GRASP, GRASP, GRASP, GRASP]
CLOSE_STAGE = {"kind": "gripper", "command": "close"}
DRIVE = {"kind": "base", "delta": {"forward": 0.3}, "tuck": False, "carry_check": {"enabled": False}}
REL = {"kind": "move_relative", "delta_m": [0.05, 0.0, 0.0]}
POINT_PROGRAM = [
    {"kind": "move", "position_m": [1.1, 0.0, 1.0], "speed_preset": "fast"},
    {"kind": "move_relative", "delta_m": [0.3, 0.0, 0.0]},
    {"kind": "gripper", "command": "open"},
    {"kind": "wait", "steps": 4},
    {"kind": "torso", "height_m": 0.2},
    {"kind": "base", "delta": {"forward": 0.2}},
    {"kind": "grasp", "position_m": [1.0, 0.0, 0.9], "lift_m": 0.05},
    {"kind": "base", "delta": {"forward": 0.2, "lateral": 0.1}},
    {"kind": "line", "direction": [0, 0, 1], "distance_m": 0.05, "speed_preset": "slow"},
    {"kind": "twist", "angle_deg": 60},
    {"kind": "place", "position_m": [1.05, 0.05, 0.95], "release_without_contact": True},
    {"kind": "press", "position_m": [1.0, 0.0, 0.95], "normal": [0, 0, 1]},
    {"kind": "arc", "axis_point_m": [0.8, 0.0, 0.9], "axis_dir": [0, 0, 1], "angle_deg": 30},
    {"kind": "move_relative", "delta_m": [0.0, 0.1, 0.0], "speed_preset": "faster"},
]


def _json(value):
    return json.loads(json.dumps(value, sort_keys=True, default=lambda o: np.asarray(o).tolist()))


def _attempt(call):
    """The call's value, or the error it raised (type and text): a refusal is a receipt too."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):          # the calibration probe's worker-log line
            return _json(call())
    except Exception as error:  # noqa: BLE001 - recorded, compared like any receipt
        return {"error": f"{type(error).__name__}: {error}"}


def _counted(runner, ex, counter):
    """robocasa.stage_step_receipts and robocasa.preview_step_estimates as the worker sets them."""
    runner.step_counter, ex.step_parts, runner.step_estimates = counter, {}, True
    return runner


def point_runner(world):
    ex = point_executor(world)
    for name, value in SWITCHES.items():
        setattr(ex, name, value)
    return _counted(StageRunner(ex), ex, lambda: world.steps), ex


def point_scenarios():
    out = {}
    world = PointWorld()
    runner, ex = point_runner(world)
    out["program"] = dict(result=_attempt(lambda: runner.execute(POINT_PROGRAM, continue_on_failure=True)),
                          steps=world.steps)
    world = PointWorld()
    runner, ex = point_runner(world)
    out["program_stops_at_the_first_failure"] = dict(result=_attempt(lambda: runner.execute(POINT_PROGRAM)),
                                                     steps=world.steps)
    world = PointWorld()
    runner, ex = point_runner(world)
    ex.kin, ex.base_pose = _PreviewKinematics(), (lambda: (np.zeros(3), 0.0))
    out["preview"] = dict(result=_attempt(lambda: runner.preview(POINT_PROGRAM)), steps=world.steps)
    world = PointWorld(lateral_sign=-1.0)
    runner, ex = point_runner(world)
    lateral = {"kind": "base", "delta": {"lateral": 0.25}}
    out["contradicted_constant_map"] = dict(
        result=_attempt(lambda: runner.execute([lateral, lateral], continue_on_failure=True)), steps=world.steps)
    return out


class CarrySim(SimBase):
    """test_robocasa_carry_safety.CarrySim: a holonomic base, a grip site that follows half of each arm command, a
    torso, and scripted finger openings (one reading per control step, the last one stays)."""

    def __init__(self, widths=(0.078,), **base):
        self.readings = list(widths)
        super().__init__(**base)
        self.p, self.R, self.torso, self.grippers = np.array([0.5, 0.0, 1.0]), np.eye(3), 0.1, []

    @property
    def width(self):
        return self.readings[0]

    @width.setter
    def width(self, value):
        pass

    def more(self, widths):
        self.readings = self.readings[:1] + list(widths)

    def step(self, action):
        super().step(action)
        a = np.asarray(action, float)
        self.p = self.p + 0.5 * a[0:3] * M.POS_SCALE
        self.R = M.rot_from_vec(0.5 * a[3:6] * M.ROT_SCALE) @ self.R
        self.torso += 0.01 * a[10]
        self.grippers.append(float(a[6]))
        if len(self.readings) > 1:
            self.readings.pop(0)


class LiftSettleSim(CarrySim):
    """test_robocasa_carry_safety.LiftSettleSim: open until the gripper closes, then ``closed`` in order."""

    def __init__(self, closed):
        super().__init__([0.078])
        self.closed, self.closed_steps = list(closed), 0
        self.R = M.rot_from_vec(np.array([math.pi, 0.0, 0.0]))

    @property
    def width(self):
        return 0.078 if self.closed_steps == 0 else self.closed[min(self.closed_steps, len(self.closed)) - 1]

    @width.setter
    def width(self, value):
        pass

    def step(self, action):
        super().step(action)
        self.closed_steps = self.closed_steps + 1 if self.grippers[-1] > 0 else 0


def carry_executor(widths=(0.078,), sim=None, base_map=True):
    sim = CarrySim(widths) if sim is None else sim
    ex = sim_executor(sim, pose=lambda q: (sim.p.copy(), sim.R.copy()), **SWITCHES)
    ex.tcp = lambda: (sim.p.copy(), sim.R.copy())
    ex.mount = lambda: np.array([0.3, 0.0, 0.8])
    ex.torso_height = lambda: sim.torso
    if base_map:
        ex.base_map = dict(direction=np.eye(2), yaw_sign=1.0)
    return ex, sim


def carry_run(ex, sim, stages, **options):
    runner = _counted(StageRunner(ex), ex, lambda: sim.steps)
    before = len(sim.grippers)
    result = _attempt(lambda: runner.execute(list(stages), **options))
    return dict(result=result, steps=sim.steps, grippers=sim.grippers[before:])


def carry_scenarios():
    def grasped(after, close=CLOSE, grip_target=None):
        ex, sim = carry_executor(close)
        stage = CLOSE_STAGE if grip_target is None else dict(CLOSE_STAGE, grip_target=grip_target)
        first = carry_run(ex, sim, [stage])
        sim.more(after)
        return ex, sim, first

    cases = {
        "gate_after_a_grip_shift": (lambda: grasped([GRASP] * 2 + [0.046] * 50), [REL, dict(DRIVE, carry_check={})]),
        "gate_on_a_narrowing": (lambda: grasped([0.02] * 2 + [0.0175] * 80,
                                                close=[0.078, 0.04, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02]), [REL, DRIVE]),
        "accept_insecure_grasp": (lambda: grasped([GRASP] * 2 + [0.046] * 50),
                                  [REL, dict(DRIVE, accept_insecure_grasp=True)]),
        "carry_check_fails_on_a_grip_shift": (lambda: grasped([GRASP] * 4 + [0.046] * 200),
                                              [{"kind": "base", "delta": {"forward": 0.3}, "tuck": False}]),
        "grip_shift_stops_the_drive": (lambda: grasped([GRASP] * 25 + [0.046] * 400),
                                       [dict(DRIVE, delta={"forward": 1.0})]),
        "tuck_then_drive": (lambda: grasped([GRASP] * 600),
                            [{"kind": "base", "delta": {"forward": 0.5, "yaw_deg": 30}}]),
        "loss_during_a_wait": (lambda: grasped([GRASP] * 5 + [0.001] * 50), [{"kind": "wait", "steps": 20}]),
        "torso_reads_the_guard": (lambda: grasped([GRASP] * 3 + [0.001] * 50), [{"kind": "torso", "height_m": 0.3}]),
        "loss_in_the_hold_of_a_place": (lambda: grasped([GRASP] + [0.001] * 200),
                                        [{"kind": "place", "position_m": [0.5, 0.0, 0.9]}]),
        "partial_loss": (lambda: grasped([0.02] * 200), [REL, {"kind": "wait", "steps": 10}]),
        "falling_object": (lambda: grasped([0.03, 0.02, 0.015, 0.01, 0.006, 0.003, 0.001]), [REL]),
        "drive_brakes_after_a_loss": (lambda: grasped([GRASP] * 25 + [0.02] * 400),
                                      [dict(DRIVE, delta={"forward": 1.0})]),
        "loss_in_the_carry_check": (lambda: grasped([GRASP] * 4 + [0.02] * 400),
                                    [{"kind": "base", "delta": {"forward": 0.3}, "tuck": False}]),
        "settle_steps": (lambda: grasped([0.03, 0.024, 0.022, 0.021] + [0.02] * 200), [REL]),
        "held_twist_turns_continuously": (lambda: grasped([GRASP] * 2000), [{"kind": "twist", "angle_deg": 120}]),
        "held_twist_ratchet_refused": (lambda: grasped([GRASP] * 2000),
                                       [{"kind": "twist", "angle_deg": 120, "chunk_deg": 60}]),
        "handle_twist_ratchets": (lambda: grasped([GRASP] * 2000, grip_target="fixture_handle"),
                                  [{"kind": "twist", "angle_deg": 120}]),
        "program_end_reports_the_grasp": (lambda: grasped([GRASP] * 2 + [0.046] * 200),
                                          [REL, {"kind": "wait", "steps": 2}]),
        "speed_presets_while_holding": (lambda: grasped([GRASP] * 600),
                                        [dict(REL, speed_preset="slow"), dict(REL, speed_preset="faster"),
                                         {"kind": "line", "direction": [0, 0, 1], "distance_m": 0.05,
                                          "speed_scale": 0.8}]),
    }
    out = {}
    for name, (setup, stages) in cases.items():
        ex, sim, first = setup()
        out[name] = dict(close=first, program=carry_run(ex, sim, stages))
    # A grasp stage whose lift re-records the width the gate measures from, then a drive.
    sim = LiftSettleSim([0.06] + [0.0116] * 8 + [0.0105, 0.0095] + [0.009] * 600)
    ex, sim = carry_executor(sim=sim)
    out["grasp_lift_then_drive"] = dict(
        grasp=carry_run(ex, sim, [{"kind": "grasp", "position_m": [0.55, 0.0, 0.95]}]),
        program=carry_run(ex, sim, [DRIVE, dict(REL, delta_m=[0.0, 0.03, 0.0])]))
    # A loss while the first drive probes the base command map.
    ex, sim = carry_executor(CLOSE, base_map=False)
    first = carry_run(ex, sim, [CLOSE_STAGE])
    sim.more([GRASP] + [0.001] * 400)
    out["loss_during_the_calibration_probe"] = dict(close=first, program=carry_run(ex, sim, [DRIVE]))
    # The preview of held twists with estimates.
    ex, sim = carry_executor(CLOSE + [GRASP] * 20)
    first = carry_run(ex, sim, [CLOSE_STAGE])
    ex.kin = _PreviewKinematics()
    runner = _counted(StageRunner(ex), ex, lambda: sim.steps)
    out["held_twist_preview"] = dict(close=first, preview=_attempt(lambda: runner.preview(
        [{"kind": "twist", "angle_deg": 120}, {"kind": "twist", "angle_deg": 120, "chunk_deg": 60},
         {"kind": "base", "delta": {"forward": 0.3}}, {"kind": "place", "position_m": [0.5, 0.0, 0.9]}])))
    return out


def scripted_scenario():
    """The fixed preview/preflight/execute scenario of the switched-off receipt fixture (test_robocasa_stages
    stage_scenario) with speed control and step economy on the scripted executor (carry safety needs the real
    executor's grasp reports: the carry scenarios cover it)."""
    def executor(holding):
        ex = _FakeExecutor(holding=holding)
        ex.kin, ex.torso_height = _PreviewKinematics(), lambda: 0.1
        ex.speed_control = ex.step_economy = True
        return ex

    def runner(ex):
        return _counted(StageRunner(ex), ex, lambda: len(ex.calls))
    out = {}
    out["preview"] = _attempt(lambda: runner(executor(False)).preview([
        {"kind": "torso", "height_m": 0.0}, {"kind": "base", "delta": {"forward": 0.5}},
        {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]},
        {"kind": "grasp", "position_m": [1.1, 0.0, 0.9], "transit": "auto"}, {"kind": "twist", "angle_deg": 40}]))
    out["preflight"] = _attempt(lambda: runner(executor(False)).preflight([
        {"kind": "move", "position_m": [1.0, 0.1, 1.0], "orientation": "top_down"},
        {"kind": "grasp", "position_m": [1.1, 0.0, 0.9]}, {"kind": "base", "xy": [1, 1]}]))
    ex = executor(True)
    ex.grasp_width, ex.gripper_width = 0.04, lambda: 0.03
    out["execute"] = _attempt(lambda: runner(ex).execute([{"kind": "grasp", "position_m": [1.1, 0.0, 0.9]},
                                                          {"kind": "base", "delta": {"forward": 0.5}},
                                                          {"kind": "line", "direction": [0, 0, 1],
                                                           "distance_m": 0.1}]))
    ex = executor(True)
    ex.kin.solve = lambda *a, **k: (np.zeros(7), 0.2, 0.0)
    out["unreachable"] = _attempt(lambda: runner(ex).execute([{"kind": "grasp", "position_m": [1.1, 0.0, 0.9]}]))
    return out


def dev_receipts():
    """Every scenario's receipts (JSON values; numpy arrays as lists)."""
    return _json(dict(point=point_scenarios(), carry=carry_scenarios(), scripted=scripted_scenario()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(FIXTURE))
    arguments = parser.parse_args(argv)
    document = dict(source="tests/robocasa_dev_receipts.py dev_receipts", receipts=dev_receipts())
    Path(arguments.out).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(f"wrote {arguments.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
