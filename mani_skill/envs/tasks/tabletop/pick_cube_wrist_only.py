from __future__ import annotations

from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env


@register_env("PickCubeWristOnly-v1", max_episode_steps=50)
class PickCubeWristOnlyEnv(PickCubeEnv):
    """PickCube with only the wrist-mounted camera available."""

    SUPPORTED_ROBOTS = ["panda_wristcam"]

    def __init__(self, *args, robot_uids: str = "panda_wristcam", **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        return []
