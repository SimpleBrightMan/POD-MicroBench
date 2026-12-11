"""Build the two small native libraries against the installed MegaMoE wheel and CANN."""
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import sysconfig


def run(*argv):
    print(shlex.join(map(str, argv)), flush=True)
    subprocess.run(list(map(str, argv)), check=True)


def main():
    import deep_ep
    import pybind11

    root = Path(__file__).resolve().parent
    out = root / "build"
    out.mkdir(exist_ok=True)
    home = Path(os.environ["ASCEND_HOME_PATH"])
    arch = home / (platform.machine() + "-linux")
    package = Path(deep_ep.__file__).resolve().parent
    sdk = package / "_kernel_src/shmem"
    lib = package / ".libs"
    if not (lib / "libshmem.so").is_file() and os.environ.get("SHMEM_ROOT"):
        sdk = Path(os.environ["SHMEM_ROOT"]).resolve()
        lib = sdk / "lib"
    if not (sdk / "include/shmem.h").is_file() or not (lib / "libshmem.so").is_file():
        raise RuntimeError("install the MegaMoE wheel and set SHMEM_ROOT for an external SHMEM SDK")
    compiler = home / "tools/bisheng_compiler/bin/bisheng"
    tik = home / "compiler/tikcpp/tikcfw"
    paths = [sdk / p for p in ("include", "src", "src/device", "src/device_simt")]
    paths += [home / p for p in ("include", "pkg_inc", "include/experiment/runtime", "include/op_common",
                                 "pkg_inc/runtime", "pkg_inc/op_common", "compiler/ascendc/act")]
    paths += [arch / p for p in ("include", "pkg_inc", "asc/atcos", "asc/include", "asc/include/adv_api", "asc/impl")]
    paths += [tik, tik / "interface", tik / "impl"]
    inc = ["-I" + str(p) for p in paths if p.is_dir()]
    info = json.loads((package / "_build_info.json").read_text())
    dynamic = info["shmem"].get("metadata_mode") == "dynamic"
    dc_compile, dc_link = [], []
    if dynamic:
        archive = Path(os.environ["SHMEM_ROOT"]) / "lib/libshmem_device.a"
        if not archive.is_file():
            raise RuntimeError("dynamic SHMEM needs the matching SHMEM_ROOT/lib/libshmem_device.a")
        dc_compile = ["-dc"]
        dc_link = ["--npu-arch=dav-3510", archive]
    version_flags = []
    for header in (tik / "lib/ascendc_api_version.h", arch / "tikcpp/tikcfw/lib/ascendc_api_version.h"):
        if header.is_file():
            version = re.search(r"^#define ASCENDC_API_VERSION (\d+)", header.read_text(), re.M)
            if version:
                version_flags.append("-DASCENDC_API_VERSION=" + version[1])
                break
    libs = ["-L" + str(home / "lib64"), "-L" + str(lib)]
    common = ["-std=c++17", "-O2", "-fPIC"]
    run(compiler, *common, "-xasc", "--npu-arch=dav-3510", "--cce-auto-infer-kernel-type=false",
        "--cce-auto-sync=off", "-DL2_CACHE_HINT", "-DNOT_DYNAMIC_COMPILE", *version_flags, *dc_compile, *inc,
        "-c", root / "native/kernel.cpp", "-o", out / "kernel.o")
    run(compiler, "-shared", "--cce-fatobj-link", out / "kernel.o", *dc_link, *libs, "-Wl,--no-as-needed",
        "-lruntime", "-lascendcl", "-lshmem", "-lplatform", "-ltiling_api", "-lregister", "-ldl",
        "-Wl,-soname,libpod_kernel.so", "-o", out / "libpod_kernel.so")
    run(os.environ.get("CXX", "c++"), *common, "-shared", *inc, "-I" + pybind11.get_include(),
        "-I" + sysconfig.get_path("include"), root / "native/host.cpp", "-L" + str(out), *libs,
        "-Wl,-rpath,$ORIGIN/build", "-lpod_kernel", "-lshmem", "-lascendcl", "-lhcomm", "-lc_sec",
        "-lplatform", "-ltiling_api", "-o", root / ("_pod" + sysconfig.get_config_var("EXT_SUFFIX")))
    run(sys.executable, "-c", "from deep_ep._native import require_native; require_native('build'); import _pod")


if __name__ == "__main__":
    main()
