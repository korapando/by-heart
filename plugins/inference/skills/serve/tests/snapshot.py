"""What the launcher does for one recipe and profile, as plain data.

test_inference.py compares snapshot() with the goldens in goldens.py. No Docker, GPU,
downloads, weight files or network calls are used.
"""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch


def snapshot(module: ModuleType, name: str, profile: str) -> dict[str, Any]:
    """The launcher's docker argv, verified files and health classification for one profile."""
    # A fixed shell-sensitive home makes the full mount argv reproducible.
    with patch.object(module.Path, "home", return_value=Path("/golden/home with spaces $literal")):
        recipe = module.load_recipe(name, profile)
    files: list[str] = []

    def record_verified(_recipe: SimpleNamespace, filename: str) -> bool:
        files.append(filename)
        return True

    with patch.object(module, "verified", side_effect=record_verified):
        module.verify_files(recipe)
    health: dict[str, Any] = {"path": recipe.health_path, "ready": [], "starting": []}
    container = {"State": {"Running": True, "Health": {"Status": "healthy"}}}
    # Ask the launcher how it reads every status code, instead of trusting a list of them.
    for code in range(100, 600):
        with patch.object(module, "http", return_value=(code, None)) as probe:
            phase = module.phase(container, recipe)
            probe.assert_called_once_with(recipe.url + recipe.health_path, recipe.health_timeout)
        if phase in {"ready", "starting"}:
            health[phase].append(code)
    return {"docker_argv": recipe.run_command, "verified_files": files, "health": health}
