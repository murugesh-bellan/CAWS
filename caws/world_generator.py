"""
Dynamic World Generator using LLM
Generates alternative scenarios for any given prompt
Uses Anthropic Claude for creative world generation
"""

import logging
import json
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
            # Don't decrement num_worlds - we want baseline PLUS num_worlds new worlds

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

Generate {num_worlds} alternative worlds and respond in JSON format with the following structure:

{{
  "worlds": [
    {{
      "name": "Short descriptive name (3-5 words)",
      "condition": "Clear description of what changes in this scenario (1-2 sentences)",
      "impact": "positive|negative|neutral|mixed",
      "causal_factors": ["factor1", "factor2"]
    }}
  ]
}}

Important:
- Make each scenario substantially different
- Focus on factors that would logically affect the outcome (e.g., demand, supply, competition, resources, constraints, timeline, market conditions)
- Be specific with numbers/percentages where relevant
- Ensure scenarios are realistic, not far-fetched
- Respond ONLY with valid JSON"""

        return prompt

    def _parse_world_response(self, response_text: str) -> List[World]:
        """Parse JSON LLM response into World objects"""

        try:
            data = json.loads(response_text)
            worlds = []

            for i, world_data in enumerate(data.get("worlds", [])):
                world = World(
                    id=f"world_{i+1}",
                    name=world_data.get("name", f"World {i+1}"),
                    description=f"Alternative scenario: {world_data.get('name', f'World {i+1}')}",
                    condition=world_data.get("condition", ""),
                    expected_impact=world_data.get("impact", "neutral"),
                    causal_factors=world_data.get("causal_factors", [])
                )
                worlds.append(world)

            return worlds

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response from world generator: {e}")
            logger.error(f"Raw response: {response_text}")
            return []
        except Exception as e:
            logger.error(f"Error parsing world response: {e}")
            return []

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
