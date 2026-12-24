#!/usr/bin/env python3
"""package_runtime.py VERSION PYTHON SITE_PACKAGES OUTPUT_FOLDER: packs the engine and all it runs with into one archive.

PYTHON is the folder of a relocatable Python 3.12, SITE_PACKAGES has jinja2, markupsafe and tokenizers.
Needs build/libnemochonk.so. The archive holds everything but the model, glibc and libstdc++.
"""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "README.md", "LICENSE", "NOTICE", "CONFIGURATION.md", "build/libnemochonk.so", "full/full.manifest", "full/blocks.tsv",
    "scripts/native_server.py", "scripts/chat_template.jinja", "scripts/check_checkpoint.py", "scripts/checkpoint.sha256",
    "scripts/test_native_server.py", "scripts/test_native_api.py",
]
ROCM = Path("toolchain/rocm-python/_rocm_sdk_core")
LIBRARIES = [
    "libamd_comgr.so.3", "libamdhip64.so.7", "libhsa-amd-aqlprofile64.so.1", "libhsa-runtime64.so.1", "librocm_kpack.so.0",
    "librocprofiler-register.so.0", "llvm/lib/libclang-cpp.so.24.0git", "llvm/lib/libLLVM.so.24.0git",
    *("rocm_sysdeps/lib/librocm_sysdeps_" + name for name in (
        "bz2.so", "drm_amdgpu.so.1", "drm.so.2", "elf.so.1", "liblzma.so.5", "numa.so.1", "z.so.1", "zstd.so.1")),
]
ROCM_LICENSES = {"amd_comgr/LICENSE.txt": "comgr.txt", "hsa-amd-aqlprofile/LICENSE.md": "aqlprofile.md",
                 "rocprofiler-register/LICENSE.md": "rocprofiler-register.md", "rocr/LICENSE.md": "rocr.md"}
UNUSED_PYTHON = ["test", "idlelib", "tkinter", "turtledemo", "ensurepip", "lib2to3", "site-packages", "__pycache__", "config-*", "_tkinter*",
                 "_sysconfigdata*"]  # only for building extensions, and full of the build machine's paths


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)  # follows links


def main():
    version, python, packages, output = sys.argv[1], *map(Path, sys.argv[2:])
    name = f"nemochonk-engine-{version}-linux-x86_64"
    folder = output / name
    folder.mkdir(parents=True)
    for file in FILES:
        copy(ROOT / file, folder / file)
    copy(ROOT / "deploy/runtime/nemochonk", folder / "nemochonk")
    for library in LIBRARIES:
        copy(ROOT / ROCM / "lib" / library, folder / ROCM / "lib" / library)

    copy(python / "bin/python3.12", folder / "python/bin/python3.12")
    shutil.copytree(python / "lib/python3.12", folder / "python/lib/python3.12", symlinks=True,
                    ignore=shutil.ignore_patterns(*UNUSED_PYTHON))
    for package in ("jinja2", "markupsafe", "tokenizers"):
        for source in [packages / package, *packages.glob(package + "-*.dist-info")]:
            shutil.copytree(source, folder / "python/lib/python3.12/site-packages" / source.name,
                            ignore=shutil.ignore_patterns("__pycache__"))

    shutil.copytree(ROOT / "deploy/licenses", folder / "licenses")
    for source, target in ROCM_LICENSES.items():
        copy(ROOT / ROCM / "share/doc" / source, folder / "licenses" / target)
    copy(python / "lib/python3.12/LICENSE.txt", folder / "licenses/python.txt")

    files = sorted(path.relative_to(folder) for path in folder.rglob("*") if path.is_file())
    sums = subprocess.run(["sha256sum", *map(str, files)], cwd=folder, check=True, capture_output=True, text=True).stdout
    (folder / "SHA256SUMS").write_text(sums)
    archive = output / (name + ".tar.zst")
    subprocess.run(["tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "-I", "zstd -19 -T0",
                    "-cf", str(archive), "-C", str(output), name], check=True)
    total = subprocess.run(["sha256sum", archive.name], cwd=output, check=True, capture_output=True, text=True).stdout
    (output / (archive.name + ".sha256")).write_text(total)
    print(archive, archive.stat().st_size, total.split()[0])


if __name__ == "__main__":
    main()
