"""RoboCasa365 deployment binding: the PandaOmron control identity inside RoboCasa kitchens.

A binding names one supported robot/environment combination; it adds no support for that robot to another
environment and never substitutes another robot. RoboCasa needs no asset paths here: the kitchen, its fixtures
and the robot model come from the installed robocasa/robosuite packages through the RPent facade.
"""
from dataclasses import dataclass

from ...model.embodiments import RobotDescription

STEP_DOMAIN = "robocasa_control_step"
# The benchmark a RoboCasa task prompt names.
BENCHMARK_NAME = "RoboCasa365"


# robocasa.cameras values: RPent's camera set (agentview and wrist) and the official policy cameras.
CAMERA_SETS = ("rpent_v1", "official_v1")


@dataclass(frozen=True)
class RoboCasaRobotBinding:
    """``cameras`` are the published actor views of RPent's camera set (robocasa.cameras='rpent_v1') as (camera_id,
    native robosuite camera); ``official_cameras`` are the official RoboCasa365 policy cameras
    (robocasa.cameras='official_v1'). ``arm`` is the public arm slot the single arm occupies."""

    robot: RobotDescription
    robosuite_robot: str
    arm: str
    cameras: tuple
    official_cameras: tuple

    def camera_table(self, camera_set="rpent_v1"):
        """The run's actor cameras as (camera_id, native robosuite camera), in observation order: RPent's set or the
        official set."""
        if camera_set == "official_v1":
            return self.official_cameras
        if camera_set != "rpent_v1":
            raise ValueError(f"unsupported_robocasa_camera_set:{camera_set}")
        return self.cameras

    def camera_ids(self, camera_set="rpent_v1"):
        """The actor camera ids a run publishes, in observation order (robocasa.cameras selects the set)."""
        return tuple(camera for camera, _native in self.camera_table(camera_set))


PANDA_OMRON = RobotDescription(robot_model_id="panda-omron", frame_id="robocasa_world",
                               tcp_config_id="panda-omron-eef-v1")

_ROBOCASA_ROBOTS = {
    PANDA_OMRON.robot_model_id: RoboCasaRobotBinding(
        robot=PANDA_OMRON,
        robosuite_robot="PandaOmron",
        arm="right",
        cameras=(("agentview", "robot0_agentview_left"), ("wrist", "robot0_eye_in_hand")),
        # The cameras of the official RoboCasa365 policy observations (the gym wrapper's camera list, in its order).
        official_cameras=(("agentview", "robot0_agentview_left"), ("agentview_right", "robot0_agentview_right"),
                          ("wrist", "robot0_eye_in_hand")),
    ),
}


def get_robocasa_robot(robot_model_id: str = PANDA_OMRON.robot_model_id) -> RoboCasaRobotBinding:
    """Select an explicitly supported binding; never substitute another robot."""
    try:
        return _ROBOCASA_ROBOTS[robot_model_id]
    except (KeyError, TypeError):
        raise ValueError(f"unsupported_robocasa_robot: {robot_model_id!r}") from None
