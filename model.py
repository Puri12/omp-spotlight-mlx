import pathlib
import platform
import sys
from typing import NamedTuple


class Model(NamedTuple):
    name: str
    # A fixed commit lets cached files load without contacting Hugging Face.
    revision: str
    heads: pathlib.Path | None


HERE = pathlib.Path(__file__).parent
MODELS = {
    "qwen3-1.7b": Model("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", HERE / "heads-qwen3-1.7b.json"),
    "granite-4.0-1b": Model("ibm-granite/granite-4.0-1b-base", "15148e99f8ca689325e2067ba282b23dec6670c7", HERE / "heads-granite-4.0-1b.json"),
    "qwen3.5-0.8b": Model("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68", HERE / "heads-qwen3.5-0.8b.json"),
}
DEFAULT = "qwen3-1.7b"
MINICPM = "openbmb/MiniCPM5-1B-Base"
SUNBEAM = "alexandernicholson/sunbeam-1-tiny"
ADAPTIVE = "mlx-sunbeam-adaptive-4bit"
sunbeam = Model(SUNBEAM, "a6d6fd088b6dd351fcf74deec42318e86d4e2c72", None)
if sys.platform == "darwin" and platform.machine() == "arm64":
    MODELS["mlx-qwen3-1.7b"] = MODELS[DEFAULT]
    MODELS["mlx-minicpm5-1b-8bit"] = Model(
        MINICPM, "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987", HERE / "heads-minicpm5-1b-8bit.json"
    )
    MODELS[ADAPTIVE] = sunbeam
    for suffix in ("", "-8bit", "-4bit"):
        for level in ("low", "medium", "high"):
            MODELS[f"mlx-sunbeam-{level}{suffix}"] = sunbeam
else:
    for level in ("low", "medium", "high"):
        MODELS[f"sunbeam-{level}"] = sunbeam
if sys.platform == "linux":
    DEFAULT = "sunbeam-medium"
FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
WEIGHTS = ("model.safetensors",)
QWEN35_WEIGHTS = ("model.safetensors.index.json", "model.safetensors-00001-of-00001.safetensors")


def sunbeam_scorer(folder: pathlib.Path, choice: str):
    """Only import the selected engine inside the inference process."""
    if choice.startswith("sunbeam-"):
        from sunbeam_torch import SunbeamScorer

        return SunbeamScorer(folder, choice.removeprefix("sunbeam-"))
    if choice == ADAPTIVE:
        from sunbeam_student import AdaptiveScorer

        return AdaptiveScorer(folder)
    from sunbeam_mlx import SunbeamScorer

    return SunbeamScorer(folder, choice)


def fetch(model, revision, report=lambda text: None, cache_dir=None):
    """Download whatever is missing and return the model's folder."""
    from huggingface_hub import hf_hub_download
    from tqdm import tqdm

    class Progress(tqdm):
        def __init__(self, *args, **options):
            options.pop("name", None)
            super().__init__(*args, **options)
            self.done = self.initial

        def update(self, n=1):
            self.done += n or 0
            if self.total:
                report(f"downloading model {min(100, int(100 * self.done / self.total))}%")
            return super().update(n)

    files = FILES + (QWEN35_WEIGHTS if model.startswith("Qwen/Qwen3.5-") else WEIGHTS)
    if model == MINICPM:
        files = ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors.index.json", "model-00000-of-00001.safetensors")
    elif model == SUNBEAM:
        files = (
            "sunbeam_config.json", "tokenizer.json", "tokenizer_config.json", "sunbeam_heads.safetensors",
            "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        )
    for name in files:
        path = hf_hub_download(model, name, revision=revision, cache_dir=cache_dir, tqdm_class=Progress)
    report("loading")
    return pathlib.Path(path).parent
