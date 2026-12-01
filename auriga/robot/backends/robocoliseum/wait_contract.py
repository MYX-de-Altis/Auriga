"""robot_wait tool definition for RoboColiseum."""
from .contract import wait_definition as base_wait_definition

WAIT_HEAD = ('Explicitly hold the measured arm joints and retain gripper commands for 1–256 CoRobot control rows. '
             'Every row consumes the official task budget. ')
WAIT_TAIL = ('Control rows cannot be converted into a fixed physical duration. '
             'Returns saved chronological observations and measured feedback; never infers task success or automatically retries.')
WAIT_DESCRIPTION = (WAIT_HEAD + 'robot_observe, wall-clock sleep and a model finishing its response do not '
                    'send rows. Choose a wait when settling is needed. ' + WAIT_TAIL)


def wait_definition(config):
    """The robot_wait definition of ``config`` (robocoliseum backend)."""
    return base_wait_definition(config.robocoliseum.action_timeout_s, WAIT_DESCRIPTION)
