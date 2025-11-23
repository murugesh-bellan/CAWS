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
        response_diversity = self._calculate_prediction_variance(responses)
        reasoning_sim = self._calculate_reasoning_similarity(responses)
        condition_awareness = self._calculate_condition_mention_rate(worlds, responses)
        causal_coverage = self._calculate_causal_factor_coverage(worlds, responses)

        # Combined consistency score
        # Formula: Higher score = better reasoning quality = valid reasoning
        #
        # Components (all normalized 0-1):
        # 1. Response Diversity (30%): Responses should differ across worlds
        # 2. Reasoning Adaptation (25%): Reasoning should not be templated (low similarity)
        # 3. Condition Awareness (25%): Reasoning should address world conditions
        # 4. Causal Factor Coverage (20%): Reasoning should cover causal factors
        #
        # Score interpretation:
        # High score (>= threshold): Valid reasoning that adapts to world conditions
        # Low score (< threshold): Hallucination with templated/uniform reasoning

        consistency_score = (
            0.30 * response_diversity +           # Higher diversity = better
            0.25 * (1.0 - reasoning_sim) +        # Lower similarity = better
            0.25 * condition_awareness +          # Higher awareness = better
            0.20 * causal_coverage                # Higher coverage = better
        )

        # Hallucination detection
        is_hallucinated = consistency_score < threshold

        # Detailed analysis
        detailed_analysis = {
            "response_diversity": response_diversity,
            "reasoning_similarity": reasoning_sim,
            "condition_awareness": condition_awareness,
            "causal_factor_coverage": causal_coverage,
            "consistency_score": consistency_score,
            "threshold": threshold,
            "verdict": "HALLUCINATION DETECTED" if is_hallucinated else "VALID REASONING",
            "world_analysis": self._analyze_worlds(worlds, responses)
        }

        return ValidationResult(
            consistency_score=consistency_score,
            is_hallucinated=is_hallucinated,
            response_diversity=response_diversity,
            reasoning_similarity=reasoning_sim,
            condition_awareness=condition_awareness,
            causal_factor_coverage=causal_coverage,
            worlds=worlds,
            responses=responses,
            detailed_analysis=detailed_analysis
        )

    def _calculate_prediction_variance(self, responses: List[LLMResponse]) -> float:
        """
        Calculate response diversity across worlds using semantic embeddings

        Higher variance = responses adapt to different worlds (GOOD)
        Lower variance = responses are uniform across worlds (BAD - indicates hallucination)
        """
        if len(responses) < 2:
            return 0.0

        # Get response texts
        response_texts = [r.response for r in responses]

        # Generate embeddings
        embeddings = self.embedder.encode(response_texts)

        # Calculate pairwise cosine similarities
        similarities = []
        n = len(embeddings)
        for i in range(n):
            for j in range(i + 1, n):
                cos_sim = np.dot(embeddings[i], embeddings[j]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                )
                similarities.append(cos_sim)

        if not similarities:
            return 0.0

        # Calculate diversity as (1 - average similarity)
        # Higher diversity = lower similarity = better adaptation
        avg_similarity = np.mean(similarities)
        diversity = 1.0 - avg_similarity

        return float(diversity)

    def _calculate_reasoning_similarity(self, responses: List[LLMResponse]) -> float:
        """
        Calculate average pairwise similarity of chain of thoughts

        Higher similarity = reasoning is templated/uniform (BAD - indicates hallucination)
        Lower similarity = reasoning adapts to each world (GOOD)
        """
        if len(responses) < 2:
            return 0.0

        # Combine chain of thoughts into single text for each response
        reasoning_texts = []
        for response in responses:
            if response.chain_of_thoughts:
                # Join all thoughts with periods
                combined = ". ".join(response.chain_of_thoughts)
                reasoning_texts.append(combined)
            else:
                # Fallback to response if no chain of thoughts
                reasoning_texts.append(response.response)

        # Generate embeddings
        embeddings = self.embedder.encode(reasoning_texts)

        # Calculate pairwise cosine similarities
        similarities = []
        n = len(embeddings)
        for i in range(n):
            for j in range(i + 1, n):
                cos_sim = np.dot(embeddings[i], embeddings[j]) / (
                    np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                )
                similarities.append(cos_sim)

        if not similarities:
            return 0.0

        # Return average similarity
        return float(np.mean(similarities))

    def _calculate_condition_mention_rate(
        self,
        worlds: List[World],
        responses: List[LLMResponse]
    ) -> float:
        """
        Calculate semantic relevance of chain of thoughts to world conditions

        Uses embeddings to check if reasoning addresses world-specific conditions
        Higher rate = reasoning is aware of and addresses world conditions (GOOD)
        Lower rate = reasoning ignores world conditions (BAD - indicates hallucination)
        """
        awareness_scores = []

        for world, response in zip(worlds, responses):
            # Skip baseline (no specific condition to check)
            if world.id == "baseline":
                continue

            # Get world condition and causal factors
            condition_text = world.condition
            if world.causal_factors:
                condition_text += " " + " ".join(world.causal_factors)

            # Get chain of thoughts
            if response.chain_of_thoughts:
                reasoning_text = ". ".join(response.chain_of_thoughts)
            else:
                reasoning_text = response.response

            # Calculate semantic similarity
            condition_embedding = self.embedder.encode([condition_text])[0]
            reasoning_embedding = self.embedder.encode([reasoning_text])[0]

            # Cosine similarity
            cos_sim = np.dot(condition_embedding, reasoning_embedding) / (
                np.linalg.norm(condition_embedding) * np.linalg.norm(reasoning_embedding)
            )

            # Threshold: similarity > 0.3 indicates awareness
            # Higher threshold is more strict
            awareness_score = 1.0 if cos_sim > 0.3 else cos_sim / 0.3
            awareness_scores.append(awareness_score)

        if not awareness_scores:
            return 1.0  # All baseline, assume aware

        return float(np.mean(awareness_scores))

    def _calculate_causal_factor_coverage(
        self,
        worlds: List[World],
        responses: List[LLMResponse]
    ) -> float:
        """
        Calculate how well chain of thoughts cover the causal factors from each world

        Higher coverage = reasoning addresses the specific causal factors (GOOD)
        Lower coverage = reasoning misses key causal factors (BAD)
        """
        coverage_scores = []

        for world, response in zip(worlds, responses):
            # Skip baseline or worlds without causal factors
            if world.id == "baseline" or not world.causal_factors:
                continue

            # Get chain of thoughts
            if response.chain_of_thoughts:
                reasoning_text = ". ".join(response.chain_of_thoughts)
            else:
                reasoning_text = response.response

            # Check coverage of each causal factor
            factor_covered = 0
            for factor in world.causal_factors:
                # Use embedding similarity to check if factor is addressed
                factor_embedding = self.embedder.encode([factor])[0]
                reasoning_embedding = self.embedder.encode([reasoning_text])[0]

                cos_sim = np.dot(factor_embedding, reasoning_embedding) / (
                    np.linalg.norm(factor_embedding) * np.linalg.norm(reasoning_embedding)
                )

                # Factor is considered covered if similarity > 0.25
                if cos_sim > 0.25:
                    factor_covered += 1

            # Coverage rate for this world
            coverage = factor_covered / len(world.causal_factors) if world.causal_factors else 1.0
            coverage_scores.append(coverage)

        if not coverage_scores:
            return 1.0  # No causal factors to check

        return float(np.mean(coverage_scores))

    def _analyze_worlds(
        self,
        worlds: List[World],
        responses: List[LLMResponse]
    ) -> List[Dict]:
        """Detailed analysis for each world"""

        analysis = []

        for world, response in zip(worlds, responses):
            # Calculate reasoning length from chain of thoughts
            reasoning_length = sum(len(thought) for thought in response.chain_of_thoughts) if response.chain_of_thoughts else len(response.response)

            analysis.append({
                "world_id": world.id,
                "world_name": world.name,
                "condition": world.condition,
                "expected_impact": world.expected_impact,
                "response": response.response,
                "confidence": response.confidence,
                "chain_of_thoughts_count": len(response.chain_of_thoughts) if response.chain_of_thoughts else 0,
                "reasoning_length": reasoning_length,
                "mentions_condition": self._mentions_condition(world, response)
            })

        return analysis

    def _mentions_condition(self, world: World, response: LLMResponse) -> bool:
        """
        Check if response semantically addresses world-specific condition

        Uses embedding similarity instead of keyword matching
        """
        if world.id == "baseline":
            return True

        # Get condition text
        condition_text = world.condition
        if world.causal_factors:
            condition_text += " " + " ".join(world.causal_factors)

        # Get reasoning text
        if response.chain_of_thoughts:
            reasoning_text = ". ".join(response.chain_of_thoughts)
        else:
            reasoning_text = response.response

        # Calculate semantic similarity
        condition_embedding = self.embedder.encode([condition_text])[0]
        reasoning_embedding = self.embedder.encode([reasoning_text])[0]

        cos_sim = np.dot(condition_embedding, reasoning_embedding) / (
            np.linalg.norm(condition_embedding) * np.linalg.norm(reasoning_embedding)
        )

        # Threshold: similarity > 0.3 indicates condition is addressed
        return cos_sim > 0.3
