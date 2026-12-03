import os
import runpy
import sys

LAYER_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["VK_LAYER_PATH"] = LAYER_DIR
os.environ["VK_INSTANCE_LAYERS"] = "VK_LAYER_DOZEN_compat"
os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/dzn_icd.json"
os.environ.setdefault("MS_SKIP_ASSET_DOWNLOAD_PROMPT", "1")

import sapien
import mani_skill.envs
import mani_skill.envs.sapien_env as sapien_env
from mani_skill.envs.utils.system.backend import parse_sim_and_render_backend as original_parse


def parse_with_dozen(sim_backend, render_backend):
    info = original_parse(sim_backend, render_backend)
    info.render_device = sapien.Device("pci:0")
    info.render_backend = "dozen"
    return info


sapien_env.parse_sim_and_render_backend = parse_with_dozen

if len(sys.argv) < 2:
    raise SystemExit("usage: python run_maniskill_dozen.py <script.py> [args...]")

script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
