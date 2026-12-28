"""The one place for settings.

Each setting is a TRAIN_* environment variable, read here once, with its default.
"""

import os
import pathlib

KIT = pathlib.Path(__file__).resolve().parent  # this scripts folder


def env(name: str, default: str = "", kind: str | None = None) -> str:
    """Read the setting TRAIN_<name>.

    A path setting (kind 'path') or a command (kind 'exe', only when it has a slash) is made
    absolute and exported as such, because the processes started later run in other folders.

    Args:
        name: The setting's name, without the TRAIN_ prefix.
        default: The value when the variable is unset.
        kind: None, 'path' or 'exe'. Each os.pathsep-separated part is made absolute.

    Returns:
        The setting's value.
    """
    value = os.environ.get("TRAIN_" + name, default)
    if kind and value:
        parts = []
        for part in value.split(os.pathsep):
            if kind == "path":
                parts.append(str(pathlib.Path(part).expanduser().resolve()))
            elif os.sep in part or part.startswith("~"):
                parts.append(os.path.abspath(os.path.expanduser(part)))
            else:
                parts.append(part)
        value = os.pathsep.join(parts)
        os.environ["TRAIN_" + name] = value
    return value


MODEL = env("MODEL", "Qwen/Qwen3.8-27B")  # the model being taught
BASE_GGUF = env("BASE_GGUF", "Qwen3.8-27B-UD-Q6_K.gguf")  # its GGUF, inside TRAIN_MODELS_DIR
ENGINE_IMAGE = env(  # llama.cpp server
    "ENGINE_IMAGE",
    "ghcr.io/ggml-org/llama.cpp@sha256:a475c08c7c472425e3ebf7f6be9c6cb3a17e82ec28070ddeb22fffe3ca754a94",
)
CONVERTER_IMAGE = env(  # llama.cpp converter
    "CONVERTER_IMAGE",
    "ghcr.io/ggml-org/llama.cpp@sha256:2eff8fc08da6e3c97e41c9fa599fcf1fc6dec562511ca17a42587082a487ccb5",
)
# Not a key: a self-hosted server checks none, but the tinker client refuses an api_key without
# the 'tml-' prefix.
LOCAL_PLACEHOLDER = "tml-local-card-no-key"
