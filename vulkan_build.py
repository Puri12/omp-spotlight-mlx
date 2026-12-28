"""Build the Vulkan runtime and convert a backbone for it. Everything goes to the user cache, nothing is installed."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).parent
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9"
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "omp-local-spotlight"
TOOLS = ("git", "cmake", "ninja", "c++", "glslc")


def _run(*command: str | Path, cwd: Path | None = None) -> None:
    subprocess.run([str(part) for part in command], cwd=cwd, check=True)


@contextmanager
def _exclusive() -> Iterator[None]:
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "vulkan-build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _source() -> Path:
    source = CACHE / f"llama.cpp-{LLAMA_COMMIT[:12]}"
    if not (source / ".complete").exists():
        shutil.rmtree(source, ignore_errors=True)
        source.mkdir(parents=True)
        _run("git", "init", "-q", cwd=source)
        _run("git", "fetch", "-q", "--depth", "1", LLAMA_REPO, LLAMA_COMMIT, cwd=source)
        _run("git", "checkout", "-q", "FETCH_HEAD", cwd=source)
        (source / ".complete").touch()
    return source


def prepare(folder: Path, revision: str, layers: int, precision: str, report=lambda text: None) -> tuple[Path, Path]:
    """The compiled reader and the converted weights, made on first use."""
    with _exclusive():
        return _library(report), _weights(folder, revision, layers, precision, report)


def _library(report) -> Path:
    code = HERE / "vulkan_reader.cpp"
    key = hashlib.sha256(code.read_bytes() + LLAMA_COMMIT.encode()).hexdigest()[:12]
    built = CACHE / f"vulkan-reader-{key}.so"
    if built.exists():
        return built
    missing = [tool for tool in TOOLS if not shutil.which(tool)]
    if missing:
        raise SystemExit(f"building the Vulkan runtime needs {', '.join(missing)}")
    report("building Vulkan runtime")
    source = _source()
    build = source / "build"
    _run("cmake", "-S", source, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON",
         "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF",
         "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF")
    _run("cmake", "--build", build, "--target", "llama")
    partial = built.with_suffix(".partial")
    libraries = build / "bin"
    _run("c++", "-std=c++17", "-O2", "-Wall", "-shared", "-fPIC", code, "-o", partial, f"-I{source / 'include'}",
         f"-I{source / 'ggml' / 'include'}", f"-L{libraries}", "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{libraries}")
    partial.replace(built)
    return built


def _weights(folder: Path, revision: str, layers: int, precision: str, report) -> Path:
    from safetensors import safe_open
    from safetensors.torch import save_file

    built = CACHE / f"{revision[:12]}-L{layers}-{precision}.gguf"
    if built.exists():
        return built
    report("converting model")
    source = _source()
    with tempfile.TemporaryDirectory(dir=CACHE) as temporary:
        short = Path(temporary)
        for file in folder.iterdir():
            if file.suffix in (".json", ".txt"):
                shutil.copy(file, short / file.name)
        config = json.loads((folder / "config.json").read_text())
        config["num_hidden_layers"] = layers
        (short / "config.json").write_text(json.dumps(config))
        with safe_open(folder / "model.safetensors", "pt") as tensors:
            kept = {
                name: tensors.get_tensor(name)
                for name in tensors.keys()
                if not name.startswith("model.layers.") or int(name.split(".")[2]) < layers
            }
        save_file(kept, short / "model.safetensors", metadata={"format": "pt"})
        partial = built.with_suffix(".partial")
        _run(sys.executable, source / "convert_hf_to_gguf.py", short, "--outtype", precision, "--outfile", partial)
        partial.replace(built)
    return built
