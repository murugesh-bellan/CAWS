"""
CAWS: Consistency-Across-Worlds Supervision
A dynamic hallucination detection system for LLMs
"""

from .world_generator import WorldGenerator, World
from .llm_interface import LLMInterface, LLMResponse
from .consistency_validator import ConsistencyValidator, ValidationResult
from .caws_main import CAWS

__all__ = [
    "WorldGenerator",
    "World",
    "LLMInterface",
    "LLMResponse",
    "ConsistencyValidator",
    "ValidationResult",
    "CAWS",
]
