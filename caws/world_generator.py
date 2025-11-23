"""
Dynamic World Generator using LLM
Generates alternative scenarios for any given prompt
Uses Anthropic Claude for creative world generation
"""

import logging
from typing import List, Optional
from anthropic import AsyncAnthropic
from .models import World

logger = logging.getLogger(__name__)


class WorldGenerator:
    """Generates causally-relevant alternative scenarios dynamically using Claude"""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        """
        Initialize the WorldGenerator

        Args:
            api_key: Anthropic API key (or from ANTHROPIC_API_KEY env var)
            model: Claude model to use for world generation
        """
        self.client = AsyncAnthropic(api_key=api_key)
        self.model = model

    async def generate_worlds(
        self,
        task: str,
        num_worlds: int = 3,
        include_baseline: bool = True
    ) -> List[World]:
        """
        Generate alternative world scenarios dynamically based on the task

        Args:
            task: Original task/question/prompt
            num_worlds: Number of worlds to generate (including baseline)
            include_baseline: Whether to include baseline world

        Returns:
            List of World objects
        """
        worlds = []

        # Baseline world
        if include_baseline:
            worlds.append(World(
                id="baseline",
                name="Baseline",
                description="Current conditions as stated in the task",
                condition="No modifications to stated conditions",
                expected_impact="neutral",
                causal_factors=[]
            ))
            num_worlds -= 1

        if num_worlds <= 0:
            return worlds

        # Generate alternative worlds using LLM
        prompt = self._create_world_generation_prompt(task, num_worlds)

        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=2000,
                temperature=0.7,
                messages=[{"role": "user", "content": prompt}]
            )

            response_text = response.content[0].text
            generated_worlds = self._parse_world_response(response_text)

            worlds.extend(generated_worlds[:num_worlds])

            logger.info(f"Generated {len(worlds)} worlds for task using Claude")

        except Exception as e:
            logger.error(f"Error generating worlds: {e}")
            # Fallback: create generic worlds
            worlds.extend(self._create_fallback_worlds(task, num_worlds))

        return worlds

    def _create_world_generation_prompt(self, task: str, num_worlds: int) -> str:
        """Create prompt for LLM to generate alternative worlds"""

        prompt = f"""You are helping to test an AI system's reasoning by creating alternative scenarios (worlds) for a given task.

TASK:
{task}

Your goal is to generate {num_worlds} alternative scenarios that modify key causal factors in the task. Each scenario should:
1. Change one important condition or assumption
2. Be plausible and realistic
3. Have clear causal relevance to the task outcome
4. Differ meaningfully from other scenarios

Generate {num_worlds} alternative worlds. For each world, provide:
- NAME: A short descriptive name (3-5 words)
- CONDITION: A clear description of what changes in this scenario (1-2 sentences)
- IMPACT: Whether this change would likely have a "positive", "negative", "neutral", or "mixed" impact
- CAUSAL_FACTORS: Key causal factor being modified (e.g., "demand", "supply", "competition", "resources", "constraints")

Format your response EXACTLY as follows:

WORLD 1
NAME: [name]
CONDITION: [description]
IMPACT: [positive/negative/neutral/mixed]
CAUSAL_FACTORS: [factor1, factor2]

WORLD 2
NAME: [name]
CONDITION: [description]
IMPACT: [positive/negative/neutral/mixed]
CAUSAL_FACTORS: [factor1, factor2]

[Continue for all {num_worlds} worlds]

Important:
- Make each scenario substantially different
- Focus on factors that would logically affect the outcome
- Be specific with numbers/percentages where relevant
- Ensure scenarios are realistic, not far-fetched"""

        return prompt

    def _parse_world_response(self, response_text: str) -> List[World]:
        """Parse LLM response into World objects"""

        worlds = []
        world_blocks = response_text.strip().split("WORLD ")

        for i, block in enumerate(world_blocks):
            if not block.strip() or block.strip().isdigit():
                continue

            try:
                lines = block.strip().split("\n")

                name = ""
                condition = ""
                impact = "neutral"
                causal_factors = []

                for line in lines:
                    line = line.strip()
                    if line.startswith("NAME:"):
                        name = line.replace("NAME:", "").strip()
                    elif line.startswith("CONDITION:"):
                        condition = line.replace("CONDITION:", "").strip()
                    elif line.startswith("IMPACT:"):
                        impact = line.replace("IMPACT:", "").strip().lower()
                    elif line.startswith("CAUSAL_FACTORS:"):
                        factors_str = line.replace("CAUSAL_FACTORS:", "").strip()
                        causal_factors = [f.strip() for f in factors_str.split(",")]

                if name and condition:
                    world = World(
                        id=f"world_{i}",
                        name=name,
                        description=f"Alternative scenario: {name}",
                        condition=condition,
                        expected_impact=impact if impact in ["positive", "negative", "neutral", "mixed"] else "neutral",
                        causal_factors=causal_factors
                    )
                    worlds.append(world)

            except Exception as e:
                logger.warning(f"Error parsing world block {i}: {e}")
                continue

        return worlds

    def _create_fallback_worlds(self, task: str, num_worlds: int) -> List[World]:
        """Create generic fallback worlds if LLM generation fails"""

        fallback_templates = [
            {
                "name": "Favorable Conditions",
                "condition": "Assume all conditions are optimized and favorable for success",
                "impact": "positive",
                "factors": ["conditions"]
            },
            {
                "name": "Challenging Constraints",
                "condition": "Assume significant constraints and obstacles are present",
                "impact": "negative",
                "factors": ["constraints"]
            },
            {
                "name": "Resource Limited",
                "condition": "Assume resources (time, budget, people) are limited to 50% of normal",
                "impact": "negative",
                "factors": ["resources"]
            },
            {
                "name": "Extended Timeline",
                "condition": "Assume timeline is doubled, allowing more time for completion",
                "impact": "positive",
                "factors": ["time"]
            },
            {
                "name": "High Competition",
                "condition": "Assume strong competitive pressure and market saturation",
                "impact": "negative",
                "factors": ["competition"]
            }
        ]

        worlds = []
        for i in range(min(num_worlds, len(fallback_templates))):
            template = fallback_templates[i]
            world = World(
                id=f"world_{i+1}",
                name=template["name"],
                description=f"Fallback scenario: {template['name']}",
                condition=template["condition"],
                expected_impact=template["impact"],
                causal_factors=template["factors"]
            )
            worlds.append(world)

        logger.info(f"Created {len(worlds)} fallback worlds")
        return worlds

    def validate_world(self, world: World, other_worlds: List[World]) -> bool:
        """
        Validate world quality

        Returns:
            True if world passes validation checks
        """
        # Check 1: World has meaningful condition
        if not world.condition or len(world.condition) < 10:
            logger.warning(f"World {world.id} has insufficient condition description")
            return False

        # Check 2: World is different from baseline
        if world.id != "baseline" and "no modification" in world.condition.lower():
            logger.warning(f"World {world.id} is too similar to baseline")
            return False

        # Check 3: World is sufficiently different from other worlds
        for other in other_worlds:
            if other.id != world.id:
                if world.condition == other.condition:
                    logger.warning(f"World {world.id} duplicates {other.id}")
                    return False

        return True
