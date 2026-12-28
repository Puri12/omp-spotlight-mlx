"""Intel GPU driver libraries for PyTorch XPU, without installing system packages.

Run directly to download them when Arch Linux has an Intel GPU but no compute runtime."""

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

PACKAGES = ("level-zero-loader", "intel-gmmlib", "intel-graphics-compiler", "intel-compute-runtime")
HOME = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache") / "omp-local-spotlight"
CACHE = HOME / "intel-gpu"
KERNELS = HOME / "intel-kernels"
LIBRARIES = CACHE / "usr" / "lib"
DRIVER = "libze_intel_gpu.so.1"
# Each library finds the ones before it by name, because they are already loaded.
LOAD_ORDER = ("libigdgmm.so.12", "libiga64.so.2", "libopencl-clang.so.*", "libigc.so.2", "libigdfcl.so.2", DRIVER, "libze_loader.so.1")
INTEL = "0x8086"


def system_has(*names):
    try:
        for name in names:
            ctypes.CDLL(name)
    except OSError:
        return False
    return True


def has_intel_gpu():
    return any(path.read_text().strip() == INTEL for path in pathlib.Path("/sys/class/drm").glob("renderD*/device/vendor"))


def activate():
    """Call before importing torch: Level Zero looks for drivers only once."""
    if sys.platform != "linux" or not has_intel_gpu():
        return
    # Compiling kernels takes seconds, so later servers reuse them.
    KERNELS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NEO_CACHE_PERSISTENT", "1")
    os.environ.setdefault("NEO_CACHE_DIR", str(KERNELS))
    # The driver would keep over 1 GB of freed buffers from memory that the whole system shares.
    os.environ.setdefault("NEOReadDebugKeys", "1")
    os.environ.setdefault("ExperimentalEnableDeviceAllocationCache", "0")
    if not LIBRARIES.exists() or system_has("libze_loader.so.1", DRIVER):
        return
    os.environ["ZE_ENABLE_ALT_DRIVERS"] = str(LIBRARIES / DRIVER)
    # oneDNN runs on Level Zero but compiles its kernels through OpenCL.
    os.environ["OCL_ICD_FILENAMES"] = str(LIBRARIES / "intel-opencl" / "libigdrcl.so")
    for pattern in LOAD_ORDER:
        # Not RTLD_GLOBAL: the LLVM inside would replace the one in torch's triton and crash it.
        ctypes.CDLL(str(next(LIBRARIES.glob(pattern))))


def install():
    urls = subprocess.run(["pacman", "-Sp", *PACKAGES], check=True, capture_output=True, text=True).stdout.split()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    # Unpacked beside the final folder, so a failed download never looks complete.
    with tempfile.TemporaryDirectory(dir=CACHE.parent) as scratch:
        scratch = pathlib.Path(scratch)
        root = scratch / "root"
        root.mkdir()
        for url in urls:
            package = scratch / url.rsplit("/", 1)[1]
            for suffix in ("", ".sig"):
                subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", f"{package}{suffix}", url + suffix], check=True)
            subprocess.run(["pacman-key", "--verify", f"{package}.sig", str(package)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["bsdtar", "-xf", str(package), "-C", str(root)], check=True)
        root.rename(CACHE)


if __name__ == "__main__":
    if sys.platform == "linux" and has_intel_gpu() and not LIBRARIES.exists() and not system_has("libze_loader.so.1", DRIVER):
        if not shutil.which("pacman"):
            sys.exit("PyTorch XPU needs the Intel compute runtime and Level Zero loader; install them with your package manager")
        install()
        print(f"Intel GPU libraries are in {CACHE}")
