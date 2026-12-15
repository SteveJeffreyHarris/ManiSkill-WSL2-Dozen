import atexit
import json
import os
import runpy
import shutil
import sys
import tempfile

LAYER_DIR = os.path.dirname(os.path.abspath(__file__))
LAYER_LIBRARY = os.path.join(LAYER_DIR, "libdozen_compat.so")
_runtime_layer_dir = tempfile.mkdtemp(prefix="maniskill-dozen-layer-")
atexit.register(shutil.rmtree, _runtime_layer_dir, ignore_errors=True)
with open(os.path.join(_runtime_layer_dir, "VkLayer_dozen_compat.json"), "w") as f:
    json.dump(
        {
            "file_format_version": "1.2.0",
            "layer": {
                "name": "VK_LAYER_DOZEN_compat",
                "type": "GLOBAL",
                "library_path": LAYER_LIBRARY,
                "api_version": "1.2.0",
                "implementation_version": "1",
                "description": "Dozen compatibility layer for SAPIEN",
            },
        },
        f,
    )
os.environ["VK_LAYER_PATH"] = _runtime_layer_dir
os.environ["VK_INSTANCE_LAYERS"] = "VK_LAYER_DOZEN_compat"
os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/dzn_icd.json"
os.environ["MS_DOZEN_NO_CUDA_INTEROP"] = "1"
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
