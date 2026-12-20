import os
import shutil

import lit.formats
from lit.llvm import llvm_config

config.name = "RING0"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir", ".sdf"]
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.ring0_obj_root, "test")

llvm_config.use_default_substitutions()
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
tool_dirs = [os.path.join(config.ring0_obj_root, "bin"), config.llvm_tools_dir]
llvm_config.add_tool_substitutions(
    ["r0-opt", "r0-gen", "r0-lower", "mlir-translate", "llc", "llvm-mc", "opt", "yaml2obj"], tool_dirs)
# The guest sources the generators compile (r0-gen spirv's shaders).
config.substitutions.append(
    ("%guest", os.path.join(config.ring0_src_root, os.pardir, "guest")))
# SPIRV-Tools' validator, when the host has it (lit `%if spirv-val`).
if shutil.which("spirv-val"):
    config.available_features.add("spirv-val")
