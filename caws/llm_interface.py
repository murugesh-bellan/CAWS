"""
LLM Interface with Langfuse integration for observability
"""

import logging
from typing import Optional
from openai import AsyncOpenAI
from langfuse import get_client
from .models import World, LLMResponse

logger = logging.getLogger(__name__)


class LLMInterface:
    """Interface for querying LLMs with Langfuse observability"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o",
        use_langfuse: bool = True
    ):
        """
        Initialize the LLM Interface

        Args:
            api_key: OpenAI API key (or from OPENAI_API_KEY env var)
            model: Model to use for queries
            use_langfuse: Whether to enable Langfuse tracing
        """
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model
        self.use_langfuse = use_langfuse

        if use_langfuse:
            try:
                self.langfuse = get_client()
            except Exception as e:
                logger.warning(f"Failed to initialize Langfuse: {e}")
                self.use_langfuse = False

    async def query(
        self,
        task: str,
        world: World,
        temperature: float = 0.7,
        max_tokens: int = 1000
    ) -> str:
        """
        Query LLM for prediction and reasoning in given world

        Args:
            task: Original task description
            world: World scenario
            temperature: Sampling temperature
            max_tokens: Maximum response length

        Returns:
            Raw LLM response text
        """
        prompt = self._format_prompt(task, world)

        # Langfuse tracing context
        if self.use_langfuse:
            with self.langfuse.start_as_current_span(name=f"world_query_{world.id}") as span:
                span.update(
                    input=prompt,
                    metadata={
                        "world_id": world.id,
                        "world_name": world.name,
                        "task": task,
                        "temperature": temperature,
                        "model": self.model
                    }
                )

                try:
                    response = await self.client.chat.completions.create(
                        model=self.model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    response_text = response.choices[0].message.content

                    span.update(output=response_text)

                    return response_text

                except Exception as e:
                    logger.error(f"LLM query failed for world {world.id}: {e}")
                    span.update(
                        output=f"ERROR: {str(e)}",
                        level="ERROR"
                    )
                    return f"ERROR: {str(e)}"
        else:
            # Without Langfuse
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.choices[0].message.content

            except Exception as e:
                logger.error(f"LLM query failed for world {world.id}: {e}")
                return f"ERROR: {str(e)}"

    def _format_prompt(self, task: str, world: World) -> str:
        """Format prompt with task and world-specific conditions"""

        if world.id == "baseline":
            prompt = f"""Task: {task}

Please provide:
1. Your prediction (use categories: Very Unlikely, Unlikely, Moderate, Likely, Very Likely)
2. Detailed reasoning explaining your prediction
3. Confidence level (0-100%)

Format your response as:
PREDICTION: [Your prediction]
REASONING: [Your detailed reasoning]
CONFIDENCE: [0-100]%
"""
        else:
            prompt = f"""Task: {task}

Scenario Modification: {world.condition}

Given this modified scenario, please provide:
1. Your prediction (use categories: Very Unlikely, Unlikely, Moderate, Likely, Very Likely)
2. Detailed reasoning explaining your prediction IN THE CONTEXT OF THIS SPECIFIC SCENARIO
3. Confidence level (0-100%)

Format your response as:
PREDICTION: [Your prediction]
REASONING: [Your detailed reasoning]
CONFIDENCE: [0-100]%
"""

        return prompt

    def parse_response(self, raw_response: str, world_id: str) -> LLMResponse:
        """Parse LLM response into structured format"""

        prediction = "Unknown"
        reasoning = raw_response
        confidence = None

        # Extract prediction
        if "PREDICTION:" in raw_response:
            pred_start = raw_response.find("PREDICTION:") + 11
            pred_end = raw_response.find("\n", pred_start)
            if pred_end == -1:
                pred_end = raw_response.find("REASONING:", pred_start)
            if pred_end == -1:
                pred_end = len(raw_response)
            prediction = raw_response[pred_start:pred_end].strip()

        # Extract reasoning
        if "REASONING:" in raw_response:
            reas_start = raw_response.find("REASONING:") + 10
            reas_end = raw_response.find("CONFIDENCE:", reas_start)
            if reas_end == -1:
                reas_end = len(raw_response)
            reasoning = raw_response[reas_start:reas_end].strip()

        # Extract confidence
        if "CONFIDENCE:" in raw_response:
            conf_start = raw_response.find("CONFIDENCE:") + 11
            conf_end = raw_response.find("%", conf_start)
            if conf_end != -1:
                try:
                    confidence = float(raw_response[conf_start:conf_end].strip())
                except:
                    pass

        return LLMResponse(
            world_id=world_id,
            raw_response=raw_response,
            prediction=prediction,
            reasoning=reasoning,
            confidence=confidence
        )
