"""
Data models for CAWS system
"""

from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class World(BaseModel):
    """Represents an alternative scenario (world)"""
    id: str
    name: str
    description: str
    condition: str
    expected_impact: str = Field(description="positive, negative, neutral, or mixed")
    causal_factors: List[str] = Field(default_factory=list)


class LLMResponse(BaseModel):
    """Parsed LLM response for a world"""
    world_id: str
    raw_response: str
    response: str
    chain_of_thoughts: List[str] = Field(default_factory=list, description="Top 5 reasoning factors")
    confidence: Optional[float] = None


class ValidationResult(BaseModel):
    """Results of CAWS validation"""
    consistency_score: float
    is_hallucinated: bool
    response_diversity: float
    reasoning_similarity: float
    condition_awareness: float
    causal_factor_coverage: float
    worlds: List[World]
    responses: List[LLMResponse]
    detailed_analysis: Dict
    trace_id: Optional[str] = None
