"""The explicit engine registry; descriptor.py holds the runtime descriptor and shared checks."""

from types import ModuleType

# Explicit imports only: no discovery or third-party engine dependencies.
from . import llamacpp
from .descriptor import Descriptor, only_keys, positive

__all__ = ["REGISTRY", "Descriptor", "only_keys", "positive"]

REGISTRY: dict[str, ModuleType] = {"llama.cpp": llamacpp}
