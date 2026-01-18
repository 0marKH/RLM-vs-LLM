"""
RLM - Recursive Language Model
A lightweight implementation for processing long documents with local LLMs.
"""

from .core import RLM
from .llm_client import LMStudioClient
from .sandbox import Sandbox

__version__ = "0.1.0"
__all__ = ["RLM", "LMStudioClient", "Sandbox"]
