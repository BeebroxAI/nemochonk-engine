#!/usr/bin/env python3
"""Build the engine and its test programs with the project-local ROCm SDK."""

import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent.parent
build_dir = Path(os.environ.get("BUILD_DIR", str(root / "build")))
build_dir.mkdir(parents=True, exist_ok=True)
exl3_source = os.environ.get("EXL3_SRC", str(root / "src/exl3.hip"))
full_model_source = os.environ.get("FULL_MODEL_SRC", str(root / "src/full_model.hip"))
gdp_source = os.environ.get("GDP_SRC", str(root / "src/gdp_decode.hip"))
sysroot = root / "toolchain/sysroot"
rocm = root / "toolchain/rocm-python"
cxx_include = sysroot / "usr/include/c++/16"
hip_link = rocm / "_rocm_sdk_core/lib/libamdhip64.so"
if not hip_link.exists():
    hip_link.symlink_to("libamdhip64.so.7")
os.environ["PYTHONPATH"] = str(rocm)


def rpath(folder):
    # Relative to the program, so the project folder can be moved.
    return "-Wl,-rpath,$ORIGIN/" + os.path.relpath(folder, build_dir.absolute())


common = [
    sys.executable, str(rocm / "hipcc"),
    "-nostdinc++", "-rtlib=libgcc",
    "-isystem", str(cxx_include),
    "-isystem", str(cxx_include / "x86_64-redhat-linux"),
    "-isystem", str(cxx_include / "backward"),
    "-L" + str(sysroot / "usr/lib64"),
    rpath(sysroot / "usr/lib64"), rpath(rocm / "_rocm_sdk_core/lib"),
    # Without this, hipcc adds the absolute path of its own library folder.
    "-no-hip-rt", "-L" + str(rocm / "_rocm_sdk_core/lib"),
    "--rocm-device-lib-path=" + str(rocm / "_rocm_sdk_core/lib/llvm/amdgcn/bitcode"),
    "--offload-arch=gfx1201", "--offload-arch=gfx1151",
    "-O2", "-std=c++20", "-ffp-contract=off", "-fno-fast-math",
    "-D__HIP_PLATFORM_AMD__", "-I" + str(root / "src"), "-pthread",
]
for output, sources in [
    ("exl3_decode_test", ["tests/exl3_decode_test.cpp", "src/exl3.hip"]),
    ("exl3_bench", ["tests/exl3_bench.cpp", "src/exl3.hip"]),
    ("exl3_ab_bench", ["tests/exl3_ab_bench.cpp", "src/exl3.hip", "tests/exl3_baseline.hip"]),
    ("exl3_real_ab", ["tests/exl3_real_ab.cpp", "src/exl3.hip", "tests/exl3_baseline.hip"]),
    ("router_ab", ["tests/router_ab.cpp"]),
    ("attention_ab", ["tests/attention_ab.cpp"]),
    ("prefill_kernels_ab", ["tests/prefill_kernels_ab.cpp"]),
    ("topk_test", ["tests/topk_test.cpp"]),
    ("gdp_ab", ["tests/gdp_ab.hip"]),
    ("native_block", ["src/native_block.hip", "src/exl3.hip"]),
    ("dsa_sequence_test", ["src/dsa_sequence.hip", "src/exl3.hip"]),
    ("dense_ffn_test", ["src/dense_ffn_test.hip", "src/exl3.hip"]),
    ("full_model", ["src/full_model.hip", "src/exl3.hip", "src/gdp_decode.hip"]),
    ("libnemochonk.so", ["src/full_model.hip", "src/exl3.hip", "src/gdp_decode.hip"]),
    ("topology", ["src/topology.cpp"]),
    ("peer_copy_check", ["tests/peer_copy_check.cpp"]),
]:
    if sys.argv[1:] and output not in sys.argv[1:]:
        continue
    replaced = {"src/exl3.hip": exl3_source, "src/full_model.hip": full_model_source, "src/gdp_decode.hip": gdp_source}
    resolved = [replaced.get(source, str(root / source)) for source in sources]
    command = common + resolved + ["-lamdhip64", "-o", str(build_dir / output)]
    if output.endswith(".so"):
        command += ["-shared", "-fPIC"]
    if output == "gdp_ab":
        # Compared with the working copy: any other version of src/gdp_decode.hip.
        command.append('-DGDP_BASELINE="' + os.path.abspath(os.environ.get("GDP_BASELINE", gdp_source)) + '"')
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=root, env=os.environ)
