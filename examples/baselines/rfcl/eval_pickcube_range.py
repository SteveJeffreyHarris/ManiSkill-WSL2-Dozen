import os
import runpy
import sys

import torch

from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.envs.utils import randomization
from mani_skill.utils.structs.pose import Pose

half_size = float(os.environ.get("CUBE_HALF_SIZE", "0.1"))
original_initialize = PickCubeEnv._initialize_episode


def initialize_with_cube_range(self, env_idx, options):
    original_initialize(self, env_idx, options)
    b = len(env_idx)
    with torch.device(self.device):
        xyz = torch.zeros((b, 3))
        xyz[:, :2] = torch.rand((b, 2)) * half_size * 2 - half_size
        xyz[:, 2] = self.cube_half_size
        qs = randomization.random_quaternions(b, lock_x=True, lock_y=True)
        self.cube.set_pose(Pose.create_from_pq(xyz, qs))


PickCubeEnv._initialize_episode = initialize_with_cube_range

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
