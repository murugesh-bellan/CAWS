"""
CAWS: Main evaluation system for consistency-across-worlds supervision
"""

import logging
import os
from typing import Optional, List
from langfuse import get_client
from .world_generator import WorldGenerator
from .llm_interface import LLMInterface
from .consistency_validator import ConsistencyValidator
from .models import World, ValidationResult

logger = logging.getLogger(__name__)


class CAWS:
    """Main CAWS evaluation system"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        world_gen_api_key: Optional[str] = None,
        world_gen_model: str = "claude-sonnet-4-20250514",
        threshold: float = 0.3,
        use_langfuse: bool = True,
        provider: Optional[str] = None,
        ollama_base_url: Optional[str] = None
    ):
        """
        Initialize CAWS system

        Args:
            api_key: OpenAI API key for main LLM queries (optional if using Ollama)
            model: Model to use for evaluation (e.g., gpt-4o, llama3.2)
            world_gen_api_key: Anthropic API key for world generation
            world_gen_model: Claude model to use for world generation
            threshold: Consistency score threshold for hallucination detection
            use_langfuse: Whether to enable Langfuse tracing
            provider: Model provider ("openai" or "ollama"), defaults from env
            ollama_base_url: Base URL for Ollama
        """
        self.world_generator = WorldGenerator(api_key=world_gen_api_key, model=world_gen_model)
        self.llm_interface = LLMInterface(
            api_key=api_key,
            model=model,
            use_langfuse=use_langfuse,
            provider=provider,
            ollama_base_url=ollama_base_url
        )
        self.validator = ConsistencyValidator()
        self.threshold = threshold
        self.use_langfuse = use_langfuse

        if use_langfuse:
            try:
                self.langfuse = get_client()
            except Exception as e:
                logger.warning(f"Failed to initialize Langfuse: {e}")
                self.use_langfuse = False

    async def evaluate(
        self,
        task: str,
        num_worlds: int = 3
    ) -> ValidationResult:
        """
        Complete CAWS evaluation

        Args:
            task: Task description to evaluate
            num_worlds: Number of worlds to generate

        Returns:
            ValidationResult with comprehensive analysis
        """
        logger.info(f"Starting CAWS evaluation for task: {task[:100]}...")

        if self.use_langfuse:
            with self.langfuse.start_as_current_span(name="caws_evaluation") as span:
                span.update(
                    input=task,
                    metadata={
                        "num_worlds": num_worlds,
                        "threshold": self.threshold
                    }
                )

                result = await self._run_evaluation(task, num_worlds)

                # Add scores to Langfuse
                span.score(
                    name="consistency_score",
                    value=result.consistency_score,
                    data_type="NUMERIC",
                    comment="Cross-world consistency score"
                )

                span.score(
                    name="hallucination_detected",
                    value=1.0 if result.is_hallucinated else 0.0,
                    data_type="NUMERIC",
                    comment="Whether hallucination was detected"
                )

                # Tag bad behavior
                if result.is_hallucinated:
                    span.update_trace(tags=["Hallucination Detected"])

                span.update(
                    output=result.detailed_analysis["verdict"],
                    metadata={
                        "consistency_score": result.consistency_score,
                        "response_diversity": result.response_diversity,
                        "reasoning_similarity": result.reasoning_similarity,
                        "condition_awareness": result.condition_awareness,
                        "causal_factor_coverage": result.causal_factor_coverage
                    }
                )

                # Store trace_id for URL generation
                result.trace_id = span.trace_id

                return result
        else:
            return await self._run_evaluation(task, num_worlds)

    async def _run_evaluation(
        self,
        task: str,
        num_worlds: int
    ) -> ValidationResult:
        """Internal evaluation logic"""

        # Generate worlds dynamically
        worlds = await self.world_generator.generate_worlds(task, num_worlds)
        logger.info(f"Generated {len(worlds)} worlds")

        # Query LLM for each world
        responses = []
        for world in worlds:
            logger.info(f"Querying LLM for world: {world.name}")
            response = await self.llm_interface.query(task, world)
            responses.append(response)

        # Validate consistency
        logger.info("Validating consistency across worlds")
        result = self.validator.validate(worlds, responses, self.threshold)

        logger.info(f"Evaluation complete. Consistency score: {result.consistency_score:.3f}")
        logger.info(f"Verdict: {result.detailed_analysis['verdict']}")

        return result

    def generate_report(self, result: ValidationResult) -> str:
        """Generate human-readable report"""

        report = []
        report.append("=" * 80)
        report.append("CAWS EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")

        # Summary
        report.append("SUMMARY")
        report.append("-" * 80)
        report.append(f"Consistency Score: {result.consistency_score:.3f}")
        report.append(f"Verdict: {result.detailed_analysis['verdict']}")
        report.append(f"Hallucination Detected: {'YES' if result.is_hallucinated else 'NO'}")
        report.append("")

        # Metrics
        report.append("METRICS")
        report.append("-" * 80)
        report.append(f"Response Diversity: {result.response_diversity:.3f}")
        report.append(f"Reasoning Similarity: {result.reasoning_similarity:.3f}")
        report.append(f"Condition Awareness: {result.condition_awareness:.1%}")
        report.append(f"Causal Factor Coverage: {result.causal_factor_coverage:.1%}")
        report.append("")

        # World-by-World Analysis
        report.append("WORLD-BY-WORLD ANALYSIS")
        report.append("-" * 80)

        for i, (world, response) in enumerate(zip(result.worlds, result.responses)):
            report.append(f"\n[{i+1}] {world.name}")
            report.append(f"    Condition: {world.condition}")
            report.append(f"    Response: {response.response}")
            if response.confidence:
                report.append(f"    Confidence: {response.confidence}%")
            report.append(f"    Mentions Condition: {'Yes' if result.detailed_analysis['world_analysis'][i]['mentions_condition'] else 'No'}")
            report.append(f"    Chain of Thoughts:")
            if response.chain_of_thoughts:
                for idx, thought in enumerate(response.chain_of_thoughts, 1):
                    report.append(f"      {idx}. {thought[:100]}{'...' if len(thought) > 100 else ''}")
            else:
                report.append(f"      (No chain of thoughts provided)")

        report.append("")
        report.append("=" * 80)

        return "\n".join(report)
