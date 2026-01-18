import requests
from typing import Optional


class LMStudioClient:
    """
    Client for interacting with LM Studio's OpenAI-compatible API.
    Handles LLM inference requests for both root and sub-models.
    """

    def __init__(self, base_url: str = "http://localhost:1234/v1"):
        """
        Initialize LM Studio client.

        Args:
            base_url: Base URL for LM Studio API (default: http://localhost:1234/v1)
        """
        self.base_url = base_url

    def generate(
        self,
        prompt: str,
        model: str = "local-model",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.7
    ) -> str:
        """
        Generate completion from LM Studio model using OpenAI-compatible API.

        Args:
            prompt: The user prompt/query
            model: Model identifier (use "local-model" for currently loaded model)
            system: System prompt for model behavior
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)

        Returns:
            Generated text response

        Raises:
            requests.RequestException: If API call fails
        """
        messages = []

        # Add system message if provided
        if system:
            messages.append({"role": "system", "content": system})

        # Add user message
        messages.append({"role": "user", "content": prompt})

        response = requests.post(
            f"{self.base_url}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False
            },
            timeout=300  # 5 minute timeout for long generations
        )
        response.raise_for_status()

        return response.json()["choices"][0]["message"]["content"]
