# src/llm/client.py
"""LLM transport layer.

Thin structured-output wrapper around either a deterministic mock backend or
an optional real Groq-hosted model (via langchain_groq).
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Callable, Type, TypeVar

from pydantic import BaseModel as _BaseModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config.settings import Config

logger = logging.getLogger(__name__)

_SchemaT = TypeVar("_SchemaT", bound=_BaseModel)

# Attempts per call before falling back to the mock. Models occasionally reply
# in prose instead of the requested structure; a second attempt usually works.
_MAX_ATTEMPTS = 2
# Bad key, no access, unknown model: retrying cannot help.
_PERMANENT_STATUS_CODES = {401, 403, 404}


class LLMClient:
    """Thin structured-output wrapper around a mock or real model backend."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._real_llm_available = False
        self._chat_model = None
        self.real_calls = 0
        self.fallback_calls = 0
        self._last_call_failed = False
        if not cfg.use_mock_llm and os.environ.get("GROQ_API_KEY"):
            try:
                from langchain_groq import ChatGroq  # type: ignore

                self._chat_model = ChatGroq(
                    model=cfg.llm_model, temperature=0
                )
                self._real_llm_available = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falling back to mock LLM backend (%s)", exc)
        if self._real_llm_available:
            self._check_model()

    def _check_model(self) -> None:
        """Ask Groq once at startup whether the key and model are usable, so a
        retired model shows up in /health and the logs before the first run.
        Never disables the real backend: the problem may be temporary."""
        try:
            from groq import Groq

            Groq(timeout=10, max_retries=0).models.retrieve(self.cfg.llm_model)
        except Exception as exc:  # noqa: BLE001
            self._last_call_failed = True
            logger.error("Groq model %r is not usable (%s)", self.cfg.llm_model, exc)

    @property
    def status(self) -> str:
        """"mock" (no key), "real", or "failing" (key set, but the most recent
        Groq request failed, so agents are getting rule-based answers)."""
        if not self._real_llm_available:
            return "mock"
        return "failing" if self._last_call_failed else "real"

    def structured_call(
        self,
        schema: Type[_SchemaT],
        system_prompt: str,
        user_prompt: str,
        mock_fn: Callable[[], _SchemaT],
    ) -> _SchemaT:
        """Return a schema instance, either from the mock backend or a real LLM."""
        if not self._real_llm_available:
            return mock_fn()
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                structured_model = self._chat_model.with_structured_output(schema)
                result = structured_model.invoke(
                    [("system", system_prompt), ("human", user_prompt)]
                )
                parsed = result if isinstance(result, schema) else schema(**dict(result))
                self.real_calls += 1
                self._last_call_failed = False
                logger.info("LLM answered %s (attempt %d)", schema.__name__, attempt)
                return parsed
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM call for %s failed (attempt %d/%d): %s",
                               schema.__name__, attempt, _MAX_ATTEMPTS, exc)
                if getattr(exc, "status_code", None) in _PERMANENT_STATUS_CODES:
                    break
        self.fallback_calls += 1
        self._last_call_failed = True
        logger.error("Real LLM call failed for %s, using mock instead", schema.__name__)
        return mock_fn()
