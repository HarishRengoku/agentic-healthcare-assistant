"""Unified LLM client factory and resilient structured-output helper."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any, Literal, TypeVar

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from baymax.config import (
    PREFERRED_FAST_LOCAL_MODELS,
    PREFERRED_LOCAL_CHAT_MODELS,
    PREFERRED_LOCAL_VISION_MODELS,
    PREFERRED_TOOL_LOCAL_MODELS,
    Settings,
    get_settings,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def list_ollama_models(base_url: str, timeout: float = 2.5) -> list[str]:
    """Query local Ollama server for pulled model names; returns [] if offline."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def resolve_local_model(
    configured: str,
    preferred: list[str],
    base_url: str,
    fallback: str,
) -> str:
    """Resolve 'auto' to the strongest available local Ollama model for 6GB VRAM."""
    if configured and configured.lower() != "auto":
        return configured

    available = list_ollama_models(base_url)
    if not available:
        return fallback

    # Match exact or prefix (e.g. 'qwen2.5:7b' matches 'qwen2.5:7b-instruct-q4_K_M')
    for candidate in preferred:
        for avail in available:
            if avail == candidate or avail.startswith(candidate):
                return avail
    # Otherwise return the first non-embedding chat model available
    for avail in available:
        if "embed" not in avail.lower():
            return avail
    return fallback


class LLMClient:
    """Shared LLM client supporting Ollama (local) and optional OpenAI/Gemini."""

    def __init__(
        self,
        settings: Settings | None = None,
        chat_model: BaseChatModel | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._chat_model = chat_model
        self._model_cache: dict[tuple[str, bool, float], BaseChatModel] = {}
        self._resolved_model_name: str | None = None
        self._resolved_fast_model_name: str | None = None
        self._resolved_tool_model_name: str | None = None

    @property
    def model_name(self) -> str:
        if self._resolved_model_name is None:
            if self.settings.llm_provider == "ollama":
                self._resolved_model_name = resolve_local_model(
                    self.settings.llm_model,
                    PREFERRED_LOCAL_CHAT_MODELS,
                    self.settings.ollama_base_url,
                    fallback="llama3.2",
                )
            else:
                self._resolved_model_name = self.settings.llm_model
        return self._resolved_model_name

    @property
    def fast_model_name(self) -> str:
        if self._resolved_fast_model_name is None:
            if self.settings.llm_provider == "ollama":
                self._resolved_fast_model_name = resolve_local_model(
                    self.settings.fast_llm_model,
                    PREFERRED_FAST_LOCAL_MODELS,
                    self.settings.ollama_base_url,
                    fallback=self.model_name,
                )
            else:
                self._resolved_fast_model_name = self.model_name
        return self._resolved_fast_model_name

    @property
    def tool_model_name(self) -> str:
        if self._resolved_tool_model_name is None:
            if self.settings.llm_provider == "ollama":
                self._resolved_tool_model_name = resolve_local_model(
                    self.settings.tool_llm_model,
                    PREFERRED_TOOL_LOCAL_MODELS,
                    self.settings.ollama_base_url,
                    fallback=self.model_name,
                )
            else:
                self._resolved_tool_model_name = self.model_name
        return self._resolved_tool_model_name

    @property
    def vision_model_name(self) -> str | None:
        if self.settings.vision_model and self.settings.vision_model.lower() != "auto":
            return self.settings.vision_model
        available = list_ollama_models(self.settings.ollama_base_url)
        for candidate in PREFERRED_LOCAL_VISION_MODELS:
            for avail in available:
                if avail == candidate or avail.startswith(candidate):
                    return avail
        return None

    def is_ollama_available(self) -> bool:
        return bool(list_ollama_models(self.settings.ollama_base_url))

    def _resolve_tier_model_name(self, tier: Literal["deep", "fast", "tool"]) -> str:
        if tier == "fast":
            return self.fast_model_name
        if tier == "tool":
            return self.tool_model_name
        return self.model_name

    def get_chat_model(
        self,
        temperature: float | None = None,
        tier: Literal["deep", "fast", "tool"] = "deep",
    ) -> BaseChatModel:
        if self._chat_model is not None:
            return self._chat_model

        temp = round(self.settings.temperature if temperature is None else temperature, 2)
        cache_key = (tier, False, temp)
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        provider = self.settings.llm_provider
        chosen_name = self._resolve_tier_model_name(tier)

        if provider == "openai":
            from langchain_openai import ChatOpenAI

            model = "gpt-4o-mini" if chosen_name == "auto" else chosen_name
            instance: BaseChatModel = ChatOpenAI(
                model=model,
                temperature=temp,
                api_key=self.settings.openai_api_key,
            )
        elif provider == "gemini":
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = "gemini-2.5-flash" if chosen_name == "auto" else chosen_name
            instance = ChatGoogleGenerativeAI(
                model=model,
                temperature=temp,
                google_api_key=self.settings.google_api_key,
            )
        else:
            instance = ChatOllama(
                model=chosen_name,
                base_url=self.settings.ollama_base_url,
                temperature=temp,
                num_ctx=4096,
            )

        self._model_cache[cache_key] = instance
        return instance

    def get_tool_chat_model(
        self,
        tools: list[Any],
        temperature: float = 0.0,
    ) -> BaseChatModel:
        """Return a tool-bound chat model (uses the dedicated tool-calling tier)."""
        base = self.get_chat_model(temperature=temperature, tier="tool")
        return base.bind_tools(tools)  # type: ignore[return-value]

    def get_json_chat_model(
        self,
        temperature: float = 0.0,
        tier: Literal["deep", "fast", "tool"] = "deep",
    ) -> BaseChatModel:
        """Return a cached JSON-constrained model for fast, reliable structured output on Ollama."""
        if self._chat_model is not None:
            return self._chat_model
        temp = round(temperature, 2)
        if self.settings.llm_provider == "ollama":
            cache_key = (tier, True, temp)
            if cache_key in self._model_cache:
                return self._model_cache[cache_key]
            chosen_name = self._resolve_tier_model_name(tier)
            instance: BaseChatModel = ChatOllama(
                model=chosen_name,
                base_url=self.settings.ollama_base_url,
                temperature=temp,
                format="json",
                num_ctx=4096,
            )
            self._model_cache[cache_key] = instance
            return instance
        return self.get_chat_model(temperature=temp, tier=tier)

    def invoke_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        tier: Literal["deep", "fast", "tool"] = "deep",
    ) -> str:
        model = self.get_chat_model(temperature=temperature, tier=tier)
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        response = model.invoke(messages)
        content = getattr(response, "content", response)
        return str(content).strip()

    def invoke_structured(
        self,
        prompt: str,
        schema: type[T],
        system_prompt: str | None = None,
        fallback_factory: Callable[[], T] | None = None,
        temperature: float = 0.0,
        tier: Literal["deep", "fast", "tool"] = "deep",
    ) -> T:
        """Invoke LLM and reliably parse output into a Pydantic schema."""
        compact_fields = _compact_schema_hint(schema)
        structured_instruction = (
            f"{prompt}\n\n"
            "CRITICAL OUTPUT FORMAT:\n"
            "Respond with ONLY a valid JSON object (no markdown fences, no commentary) with keys:\n"
            f"{compact_fields}"
        )
        try:
            model = self.get_json_chat_model(temperature=temperature, tier=tier)
            messages = []
            if system_prompt:
                messages.append(SystemMessage(content=system_prompt))
            messages.append(HumanMessage(content=structured_instruction))
            response = model.invoke(messages)
            raw = str(getattr(response, "content", response)).strip()
            parsed = _extract_json_object(raw)
            return schema.model_validate(parsed)
        except (ValueError, json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("Structured LLM parse failed for %s: %s", schema.__name__, exc)
            if fallback_factory is not None:
                return fallback_factory()
            raise


def _compact_schema_hint(schema: type[BaseModel]) -> str:
    """Build a concise JSON field guide so local 3B-8B models stay fast and accurate."""
    lines: list[str] = ["{"]
    for name, field in schema.model_fields.items():
        ann_str = str(field.annotation)
        if "DifferentialItem" in ann_str:
            hint = '[{"condition": "str", "likelihood": "High|Medium|Low", "supporting_features": ["str"]}]'
        elif "DifferentialHypothesis" in ann_str:
            hint = '[{"condition": "str", "probability": 0-100, "key_evidence": "str"}]'
        elif "MedicationGuidance" in ann_str:
            hint = (
                '[{"name": "str", "category": "OTC / First-Line|Clinician-Prescribed Reference|Supportive / Lifestyle", '
                '"typical_adult_dosage": "str", "frequency": "str", "duration": "str", "purpose": "str", "cautions": "str"}]'
            )
        elif "list[str]" in ann_str:
            hint = '["str"]'
        elif "dict[str, str]" in ann_str:
            hint = '{"lay_phrase": "clinical_term"}'
        elif "TriageLevel" in ann_str:
            hint = '"EMERGENCY|URGENT|ROUTINE|SELF_CARE"'
        elif "Literal['High', 'Medium', 'Low']" in ann_str or 'Literal["High"' in ann_str:
            hint = '"High|Medium|Low"'
        else:
            hint = getattr(field.annotation, "__name__", ann_str)
        lines.append(f'  "{name}": {hint},')
    lines.append("}")
    return "\n".join(lines)


def _extract_json_object(raw_text: str) -> Any:
    """Extract the first valid JSON object from potentially noisy LLM text."""
    cleaned = re.sub(r"<(?:thought|think)>.*?</(?:thought|think)>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Remove trailing commas before } or ] that small local models occasionally emit
    cleaned_no_trailing = re.sub(r",\s*([}\]])", r"\1", cleaned)

    for candidate in (cleaned, cleaned_no_trailing):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for text_variant in (cleaned, cleaned_no_trailing):
        for idx, ch in enumerate(text_variant):
            if ch == "{":
                try:
                    obj, _end = decoder.raw_decode(text_variant[idx:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue

    raise ValueError(f"No JSON object found in model output: {raw_text[:200]}")


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    """Return shared singleton LLMClient."""
    return LLMClient()

