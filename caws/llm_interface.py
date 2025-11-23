"""
LLM Interface with Langfuse integration for observability
Supports both OpenAI and Ollama models
"""

import logging
import json
import re
import asyncio
import os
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
        use_langfuse: bool = True,
        provider: Optional[str] = None,
        ollama_base_url: Optional[str] = None
    ):
        """
        Initialize the LLM Interface

        Args:
            api_key: OpenAI API key (or from OPENAI_API_KEY env var)
            model: Model to use for queries
            use_langfuse: Whether to enable Langfuse tracing
            provider: Model provider ("openai" or "ollama"), defaults from env MODEL_PROVIDER
            ollama_base_url: Base URL for Ollama (e.g., "http://localhost:11434")
        """
        # Determine provider
        self.provider = provider or os.getenv("MODEL_PROVIDER", "openai")
        self.model = model

        # Initialize client based on provider
        if self.provider == "ollama":
            # Use Ollama via OpenAI-compatible API
            ollama_url = ollama_base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            self.client = AsyncOpenAI(
                base_url=f"{ollama_url}/v1",
                api_key="ollama"  # Ollama doesn't need a real API key
            )
            logger.info(f"Initialized Ollama client at {ollama_url}")
        else:
            # Use OpenAI
            self.client = AsyncOpenAI(api_key=api_key)
            logger.info(f"Initialized OpenAI client")

        # Always require Langfuse
        try:
            self.langfuse = get_client()
        except Exception as e:
            logger.error(f"Failed to initialize Langfuse: {e}")
            raise

    async def query(
        self,
        task: str,
        world: World,
        temperature: float = 0.7,
        max_tokens: int = 1000,
        max_retries: int = 3
    ) -> LLMResponse:
        """
        Query LLM for prediction and reasoning in given world

        Args:
            task: Original task description
            world: World scenario
            temperature: Sampling temperature
            max_tokens: Maximum response length
            max_retries: Maximum number of retry attempts

        Returns:
            Parsed LLMResponse object
        """
        prompt = self._format_prompt(task, world)

        with self.langfuse.start_as_current_span(name=f"world_query_{world.id}") as span:
            span.update(
                input=prompt,
                metadata={
                    "world_id": world.id,
                    "world_name": world.name,
                    "task": task,
                    "temperature": temperature,
                    "model": self.model,
                    "provider": self.provider
                }
            )

            # Retry logic for robustness
            last_error = None
            for attempt in range(max_retries):
                try:
                    # O1 models have different parameters
                    is_o1_model = self.model.startswith("o1")
                    is_ollama = self.provider == "ollama"

                    if is_o1_model:
                        # O1 models don't support temperature or response_format
                        response = await self.client.chat.completions.create(
                            model=self.model,
                            max_completion_tokens=max_tokens,
                            messages=[{"role": "user", "content": prompt}]
                        )
                    elif is_ollama:
                        # Ollama models - don't use response_format, it's not well supported
                        response = await self.client.chat.completions.create(
                            model=self.model,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            messages=[{"role": "user", "content": prompt}]
                        )
                    else:
                        # Standard OpenAI models
                        response = await self.client.chat.completions.create(
                            model=self.model,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            response_format={"type": "json_object"},
                            messages=[{"role": "user", "content": prompt}]
                        )

                    # Log full response for debugging
                    logger.debug(f"API Response for world {world.id}: {response}")

                    # Check if response has choices
                    if not response.choices:
                        error_msg = f"LLM returned no choices for world {world.id} (attempt {attempt + 1}/{max_retries})"
                        logger.warning(error_msg)
                        logger.debug(f"Full response object: {response}")

                        if attempt < max_retries - 1:
                            await asyncio.sleep(1 * (attempt + 1))
                            continue

                        return LLMResponse(
                            world_id=world.id,
                            raw_response="ERROR: No choices in response",
                            response="Error",
                            chain_of_thoughts=["LLM returned no choices"],
                            confidence=None
                        )

                    response_text = response.choices[0].message.content

                    # Handle case where response content is None
                    if response_text is None:
                        error_msg = f"LLM returned None content for world {world.id} (attempt {attempt + 1}/{max_retries})"
                        logger.warning(error_msg)

                        # Check if there's a refusal or function call
                        message = response.choices[0].message
                        if hasattr(message, 'refusal') and message.refusal:
                            logger.error(f"Content was refused: {message.refusal}")
                        if hasattr(message, 'function_call') and message.function_call:
                            logger.debug(f"Function call present: {message.function_call}")

                        logger.debug(f"Full message object: {message}")

                        if attempt < max_retries - 1:
                            await asyncio.sleep(1 * (attempt + 1))  # Exponential backoff
                            continue

                        # Final attempt failed
                        span.update(
                            output="ERROR: Response content is None after all retries",
                            level="ERROR"
                        )
                        return LLMResponse(
                            world_id=world.id,
                            raw_response="ERROR: Response content is None",
                            response="Error",
                            chain_of_thoughts=["LLM returned empty response after multiple retries"],
                            confidence=None
                        )

                    span.update(output=response_text)

                    # Parse JSON response directly
                    return self._parse_json_response(response_text, world.id)

                except Exception as e:
                    last_error = e
                    logger.warning(f"LLM query attempt {attempt + 1}/{max_retries} failed for world {world.id}: {e}")

                    if attempt < max_retries - 1:
                        await asyncio.sleep(1 * (attempt + 1))  # Exponential backoff
                        continue

                    # All retries exhausted
                    logger.error(f"LLM query failed after {max_retries} attempts for world {world.id}: {last_error}")
                    span.update(
                        output=f"ERROR after {max_retries} retries: {str(last_error)}",
                        level="ERROR"
                    )
                    # Return error response
                    return LLMResponse(
                        world_id=world.id,
                        raw_response=f"ERROR: {str(last_error)}",
                        response="Error",
                        chain_of_thoughts=[f"Failed to get response after {max_retries} retries: {str(last_error)}"],
                        confidence=None
                    )

    def _format_prompt(self, task: str, world: World) -> str:
        """Format prompt with task and world-specific conditions naturally integrated"""

        # Naturally integrate world condition into the task
        if world.id == "baseline":
            full_task = task
        else:
            # Integrate the condition naturally into the task
            full_task = f"{task}\n\nContext: {world.condition}"

        # O1 and Ollama models need more explicit JSON formatting instructions
        is_o1_model = self.model.startswith("o1")
        is_ollama = self.provider == "ollama"

        if is_o1_model or is_ollama:
            prompt = f"""{full_task}

IMPORTANT: You MUST respond with ONLY valid JSON in the exact format below. Do not include any text before or after the JSON.

Required JSON format:
{{
  "response": "[Your answer or prediction]",
  "chain_of_thoughts": [
    "[Key reasoning factor 1]",
    "[Key reasoning factor 2]",
    "[Key reasoning factor 3]",
    "[Key reasoning factor 4]",
    "[Key reasoning factor 5]"
  ],
  "confidence": [Your confidence level as a number from 0-100]
}}

Rules:
1. Provide exactly 5 key reasoning factors
2. Each factor should be a complete sentence
3. Response must be valid JSON only
4. No additional text outside the JSON structure"""
        else:
            prompt = f"""{full_task}

Please analyze this and provide your response in JSON format:
{{
  "response": "[Your answer or prediction]",
  "chain_of_thoughts": [
    "[Key reasoning factor 1]",
    "[Key reasoning factor 2]",
    "[Key reasoning factor 3]",
    "[Key reasoning factor 4]",
    "[Key reasoning factor 5]"
  ],
  "confidence": [Your confidence level as a number from 0-100]
}}

Provide exactly 5 key reasoning factors that led to your response. Respond ONLY with valid JSON."""

        return prompt

    def _parse_json_response(self, response_text: str, world_id: str) -> LLMResponse:
        """Parse JSON LLM response into structured format"""

        # Handle None or empty response
        if not response_text:
            logger.error(f"Empty or None response text for world {world_id}")
            return LLMResponse(
                world_id=world_id,
                raw_response="",
                response="Error",
                chain_of_thoughts=["Empty response from LLM"],
                confidence=None
            )

        try:
            # Try direct JSON parsing first
            data = json.loads(response_text)

            return LLMResponse(
                world_id=world_id,
                raw_response=response_text,
                response=data.get("response", "Unknown"),
                chain_of_thoughts=data.get("chain_of_thoughts", []),
                confidence=data.get("confidence")
            )
        except json.JSONDecodeError as e:
            # Try to extract JSON from markdown code blocks (o1 models sometimes do this)
            logger.warning(f"Initial JSON parse failed, attempting to extract from markdown: {e}")

            # Try to find JSON in markdown code blocks
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if json_match:
                try:
                    json_text = json_match.group(1)
                    data = json.loads(json_text)

                    return LLMResponse(
                        world_id=world_id,
                        raw_response=response_text,
                        response=data.get("response", "Unknown"),
                        chain_of_thoughts=data.get("chain_of_thoughts", []),
                        confidence=data.get("confidence")
                    )
                except json.JSONDecodeError:
                    pass

            # Try to find JSON without code blocks
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                try:
                    json_text = json_match.group(0)
                    data = json.loads(json_text)

                    return LLMResponse(
                        world_id=world_id,
                        raw_response=response_text,
                        response=data.get("response", "Unknown"),
                        chain_of_thoughts=data.get("chain_of_thoughts", []),
                        confidence=data.get("confidence")
                    )
                except json.JSONDecodeError:
                    pass

            # Final fallback
            logger.error(f"Failed to parse JSON response after all attempts: {e}")
            logger.error(f"Raw response: {response_text}")

            return LLMResponse(
                world_id=world_id,
                raw_response=response_text,
                response="Error",
                chain_of_thoughts=[f"Failed to parse JSON response: {str(e)}"],
                confidence=None
            )
