"""
Consistency Validator for analyzing cross-world consistency
"""

import logging
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from .models import World, LLMResponse, ValidationResult

logger = logging.getLogger(__name__)


class ConsistencyValidator:
    """Validates reasoning consistency across worlds"""

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        """
        Initialize the ConsistencyValidator

        Args:
            embedding_model: Sentence transformer model for semantic similarity
        """
        self.embedder = SentenceTransformer(embedding_model)
        self.prediction_scale = {
            "very unlikely": 1,
            "unlikely": 2,
            "moderate": 3,
            "likely": 4,
            "very likely": 5
        }

    def validate(
        self,
        worlds: List[World],
        responses: List[LLMResponse],
        threshold: float = 0.3
    ) -> ValidationResult:
        """
        Perform complete consistency validation

        Args:
            worlds: List of world scenarios
            responses: LLM responses for each world
            threshold: Consistency score threshold for hallucination detection

        Returns:
            ValidationResult with comprehensive analysis
        """
        # Calculate component metrics
        pred_variance = self._calculate_prediction_variance(responses)
        reasoning_sim = self._calculate_reasoning_similarity(responses)
        mention_rate = self._calculate_condition_mention_rate(worlds, responses)

        # Calculate prediction uniformity
        max_variance = 4.0  # Maximum variance for 5-point scale
        pred_uniformity = 1 - (pred_variance / max_variance) if max_variance > 0 else 0

        # Combined consistency score
        consistency_score = (
            0.4 * (1 - pred_uniformity) +
            0.3 * (1 - reasoning_sim) +
            0.3 * mention_rate
        )

        # Hallucination detection
        is_hallucinated = consistency_score < threshold

        # Detailed analysis
        detailed_analysis = {
            "prediction_variance": pred_variance,
            "prediction_uniformity": pred_uniformity,
            "reasoning_similarity": reasoning_sim,
            "condition_mention_rate": mention_rate,
            "consistency_score": consistency_score,
            "threshold": threshold,
            "verdict": "HALLUCINATION DETECTED" if is_hallucinated else "VALID REASONING",
            "world_analysis": self._analyze_worlds(worlds, responses)
        }

        return ValidationResult(
            consistency_score=consistency_score,
            is_hallucinated=is_hallucinated,
            prediction_variance=pred_variance,
            reasoning_similarity=reasoning_sim,
            condition_mention_rate=mention_rate,
            worlds=worlds,
            responses=responses,
            detailed_analysis=detailed_analysis
        )

    def _calculate_prediction_variance(self, responses: List[LLMResponse]) -> float:
        """Calculate variance of predictions across worlds"""

        numerical_predictions = []
        for response in responses:
            pred = response.prediction.lower()
            # Map to numerical scale
            for key, value in self.prediction_scale.items():
                if key in pred:
                    numerical_predictions.append(value)
                    break
            else:
                # Default to middle if can't parse
                numerical_predictions.append(3)

        if len(numerical_predictions) == 0:
            return 0.0

        variance = np.var(numerical_predictions)
        return float(variance)

    def _calculate_reasoning_similarity(self, responses: List[LLMResponse]) -> float:
        """Calculate average pairwise similarity of reasoning"""

        reasonings = [r.reasoning for r in responses]

        if len(reasonings) < 2:
            return 0.0

        # Generate embeddings
        embeddings = self.embedder.encode(reasonings)

        # Calculate pairwise cosine similarities
        similarities = np.dot(embeddings, embeddings.T)

        # Average similarity (excluding diagonal)
        n = len(similarities)
        total_sim = np.sum(similarities) - n  # Subtract diagonal (self-similarity)
        avg_sim = total_sim / (n * (n - 1)) if n > 1 else 0.0

        return float(avg_sim)

    def _calculate_condition_mention_rate(
        self,
        worlds: List[World],
        responses: List[LLMResponse]
    ) -> float:
        """Calculate rate at which world conditions are mentioned in reasoning"""

        mention_count = 0
        total_worlds = 0

        for world, response in zip(worlds, responses):
            # Skip baseline
            if world.id == "baseline":
                continue

            total_worlds += 1

            # Extract key terms from condition
            condition_terms = self._extract_key_terms(world.condition)

            # Check if reasoning mentions these terms
            reasoning_lower = response.reasoning.lower()

            for term in condition_terms:
                if term.lower() in reasoning_lower:
                    mention_count += 1
                    break

        if total_worlds == 0:
            return 1.0  # All baseline

        return mention_count / total_worlds

    def _extract_key_terms(self, text: str) -> List[str]:
        """Extract key terms from condition description"""

        important_words = []
        words = text.lower().split()

        skip_words = {"the", "a", "an", "is", "are", "was", "were", "by", "to", "of", "in", "for", "on", "with"}

        for word in words:
            cleaned = word.strip(",.!?")
            if len(cleaned) > 3 and cleaned not in skip_words:
                important_words.append(cleaned)

        # Return up to 5 most important terms
        return important_words[:5]

    def _analyze_worlds(
        self,
        worlds: List[World],
        responses: List[LLMResponse]
    ) -> List[Dict]:
        """Detailed analysis for each world"""

        analysis = []

        for world, response in zip(worlds, responses):
            analysis.append({
                "world_id": world.id,
                "world_name": world.name,
                "condition": world.condition,
                "expected_impact": world.expected_impact,
                "prediction": response.prediction,
                "confidence": response.confidence,
                "reasoning_length": len(response.reasoning),
                "mentions_condition": self._mentions_condition(world, response)
            })

        return analysis

    def _mentions_condition(self, world: World, response: LLMResponse) -> bool:
        """Check if response mentions world-specific condition"""

        if world.id == "baseline":
            return True

        condition_terms = self._extract_key_terms(world.condition)
        reasoning_lower = response.reasoning.lower()

        for term in condition_terms:
            if term.lower() in reasoning_lower:
                return True

        return False
