"""The engines this server has, by the name a registry entry uses (`engine: llama`)."""
from .base import Activations, Engine
from .llama import LlamaEngine

ENGINES: dict[str, type[Engine]] = {LlamaEngine.name: LlamaEngine}

__all__ = ["Activations", "Engine", "ENGINES", "LlamaEngine"]
