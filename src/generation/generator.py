"""LLM generation component for the SA-RAG system.

Uses the OpenAI Python SDK to send the assembled prompt to a GPT model and
returns a structured response dict.

Classes
-------
SARAGGenerator
"""

import logging
import os
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

from src.generation.prompt_builder import build_prompt

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL = "gpt-4o-mini"


class SARAGGenerator:
    """LLM generator for the Sentiment-Aware RAG pipeline.

    Wraps the OpenAI chat-completion API and the prompt-builder to provide a
    single :meth:`generate` method that returns a structured answer dict.

    Args:
        model: OpenAI model name (default ``"gpt-4o-mini"``).
        api_key: OpenAI API key.  If ``None``, reads from the ``OPENAI_API_KEY``
            environment variable (populated from ``.env`` via python-dotenv).
        temperature: Sampling temperature passed to the chat-completion API.
        max_tokens: Maximum tokens in the completion.

    Attributes:
        model (str): The OpenAI model name in use.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        """Initialise the generator and validate that an API key is available.

        Args:
            model: OpenAI model name.
            api_key: Explicit API key; falls back to ``OPENAI_API_KEY`` env var.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens for the generated answer.

        Raises:
            ValueError: If no API key is found in arguments or environment.
        """
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key found. Set OPENAI_API_KEY in your .env file "
                "or pass it explicitly via the api_key argument."
            )

        self.model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = OpenAI(api_key=resolved_key)
        logger.info("SARAGGenerator initialised with model=%s", model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        query: str,
        retrieved_chunks: list[dict],
        sentiment_summary: Optional[dict] = None,
    ) -> dict:
        """Generate an answer for *query* given retrieved context and sentiment.

        Builds a full prompt using :func:`src.generation.prompt_builder.build_prompt`,
        sends it to the OpenAI chat-completion endpoint, and returns a
        structured result dict.

        Args:
            query: The user's investment question.
            retrieved_chunks: Top-k document chunks from the retriever.
            sentiment_summary: Optional aggregated sentiment dict from the
                sentiment module.

        Returns:
            Dict with keys:

            * ``answer``            – the generated text response (str)
            * ``model``             – the model name used (str)
            * ``prompt_tokens``     – tokens consumed by the prompt (int)
            * ``completion_tokens`` – tokens consumed by the completion (int)
        """
        prompt = build_prompt(query, retrieved_chunks, sentiment_summary)

        logger.debug("Sending prompt to %s (len=%d chars)", self.model, len(prompt))
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )

        choice = response.choices[0]
        answer = choice.message.content or ""
        usage = response.usage

        return {
            "answer": answer,
            "model": self.model,
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
        }
