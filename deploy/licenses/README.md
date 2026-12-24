# Libraries in the release and their sources

ROCm and the system libraries under it (`toolchain/rocm-python/_rocm_sdk_core`) are unchanged builds of TheRock, ROCm 10.1.0, commit
[`b324869fb3116353ac7eec5e6926aa3d452ac987`](https://github.com/ROCm/TheRock/tree/b324869fb3116353ac7eec5e6926aa3d452ac987).
That commit has the build scripts and patches of the `librocm_sysdeps_*` libraries in `third-party/sysdeps`, and names the exact commits of the ROCm parts.

| Files | Version | Licence | Source |
|---|---|---|---|
| `libamdhip64` | 7.16.26385 | `HIP.md` | TheRock commit above |
| `libhsa-runtime64` | ROCm 10.1.0 | `rocr.md` | TheRock commit above |
| `libhsa-amd-aqlprofile64` | ROCm 10.1.0 | `aqlprofile.md` | TheRock commit above |
| `librocprofiler-register` | ROCm 10.1.0 | `rocprofiler-register.md` | TheRock commit above |
| `librocm_kpack` | ROCm 10.1.0 | `kpack.txt` | TheRock commit above |
| `libamd_comgr` | ROCm 10.1.0 | `comgr.txt` | `ROCm/llvm-project`, commit below |
| `libLLVM`, `libclang-cpp` | 24.0.0git | `LLVM.txt` | https://github.com/ROCm/llvm-project, commit `d6f6cb691863e9258034ab48c1dfce21689d5606` |
| `librocm_sysdeps_elf` | elfutils 0.195 | `elfutils-LGPL3.txt` or `elfutils-GPL2.txt` | https://sourceware.org/elfutils/ftp/0.195/ |
| `librocm_sysdeps_numa` | numactl 2.0.19 | `numactl-LGPL2.1.txt` | https://github.com/numactl/numactl/releases/tag/v2.0.19 |
| `librocm_sysdeps_drm`, `librocm_sysdeps_drm_amdgpu` | libdrm 2.4.134 | `libdrm.txt` | https://dri.freedesktop.org/libdrm/ |
| `librocm_sysdeps_z` | zlib 1.3.2 | `zlib.txt` | https://zlib.net/ |
| `librocm_sysdeps_zstd` | zstd 1.5.7 | `zstd.txt` | https://github.com/facebook/zstd/releases/tag/v1.5.7 |
| `librocm_sysdeps_liblzma` | xz 5.8.1 | `xz-0BSD.txt` | https://github.com/tukaani-project/xz/releases/tag/v5.8.1 |
| `librocm_sysdeps_bz2` | bzip2 1.0.8 | `bzip2.txt` | https://sourceware.org/pub/bzip2/ |
| `python/` | CPython 3.12.16, build of python-build-standalone | `python.txt` | https://github.com/astral-sh/python-build-standalone |
| `tokenizers` | 0.23.3 | `tokenizers-Apache-2.0.txt` | https://github.com/huggingface/tokenizers |
| `jinja2`, `markupsafe` | 3.1.6, 3.0.4 | in their `dist-info` folders | https://github.com/pallets |
| `scripts/chat_template.jinja` | | `mistral-5-ecosystem.md` | https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-HF |

`human-eval-MIT.txt` is for the HumanEval tasks in `results/humaneval-p42.json`, which is only in the repository.

elfutils and numactl are separate shared libraries, so you can replace them with your own builds of the same name.
