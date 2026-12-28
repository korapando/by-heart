"""A PEFT adapter to GGUF, without merging.

The vendored llama.cpp converter (vendor/, with its low-rank V-head reorder) runs in the pinned
converter image.
"""

import os
import pathlib
import subprocess
import time

import settings

vendor = settings.KIT / "vendor"


def convert(
    run: pathlib.Path,
    source: str,
    base: pathlib.Path,
    log: pathlib.Path,
    out: str = "trained.gguf",
) -> list[str]:
    """Convert run/source to run/out offline, against the base's config folder.

    Args:
        run: The run folder.
        source: The PEFT adapter's folder inside it, in the converter's names.
        base: A folder holding the base model's config.json.
        log: A new file for the converter's output.
        out: The GGUF to write inside the run folder.

    Returns:
        The docker command that ran.
    """
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        "train-convert-" + str(time.time_ns()),
        "--pull=never",
        "--network",
        "none",
        "--cpus",
        "1",
        "--memory",
        "4g",
        "--memory-swap",
        "4g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--env",
        "OMP_NUM_THREADS=1",
        "--env",
        "HF_HUB_OFFLINE=1",
        "--mount",
        f"type=bind,src={vendor},dst=/kit,readonly",
        "--mount",
        f"type=bind,src={run},dst=/work",
        "--mount",
        f"type=bind,src={base},dst=/base,readonly",
        "--entrypoint",
        "python3",
        settings.CONVERTER_IMAGE,
        "/kit/convert_lora_to_gguf.py",
        "--base",
        "/base",
        "--outfile",
        "/work/" + out,
        "--outtype",
        "f32",
        "/work/" + source,
    ]
    with log.open("x") as log_file:
        subprocess.run(command, stdout=log_file, stderr=subprocess.STDOUT, check=True)
    return command
