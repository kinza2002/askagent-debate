"""
Lightweight LangChain-compatible OpenRouter chat client using httpx.
Supports .invoke(prompt) and .with_structured_output(Schema) so nodes.py
and baselines.py can run seamlessly with OPENROUTER_API_KEY without needing
extra packages.
"""
import json
import os
import re
import time
from typing import Type

import httpx
from langchain_core.messages import AIMessage
from pydantic import BaseModel

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def _clean_nbsp(obj):
    """Replace non-breaking spaces in parsed JSON keys and string values."""
    if isinstance(obj, dict):
        return {str(k).replace("\xa0", " ").strip(): _clean_nbsp(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nbsp(x) for x in obj]
    if isinstance(obj, str):
        return obj.replace("\xa0", " ").strip()
    return obj


class _StructuredOpenRouter:
    def __init__(self, parent: "OpenRouterChat", schema: Type[BaseModel]):
        self.parent = parent
        self.schema = schema

    def invoke(self, prompt: str) -> BaseModel:
        schema_json = json.dumps(self.schema.model_json_schema(), ensure_ascii=False)
        sys_msg = (
            "You must respond ONLY with a valid JSON object strictly matching this JSON Schema "
            "(include every required field, exact enum values, standard ASCII spaces, no markdown fences):\n"
            f"{schema_json}"
        )
        last_exc = None
        for attempt in range(3):
            try:
                raw = self.parent._raw_call(prompt, system=sys_msg, json_mode=True)
                raw = raw.replace("\xa0", " ")
                m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
                if not m:
                    raise ValueError(f"No JSON object found in OpenRouter reply: {raw[:200]}")
                data = _clean_nbsp(json.loads(m.group(0)))
                return self.schema.model_validate(data)
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        raise last_exc if last_exc is not None else RuntimeError("OpenRouter structured call failed")


class OpenRouterChat:
    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 700,
        reasoning_effort: str | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort

    def _raw_call(self, prompt: str, system: str | None = None, json_mode: bool = False) -> str:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in environment or .env")
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/askagent-debate",
            "X-Title": "askagent-debate",
        }
        for attempt in range(3):
            try:
                with httpx.Client(timeout=90.0) as client:
                    resp = client.post(OPENROUTER_URL, headers=headers, json=payload)
                    if resp.status_code >= 400:
                        raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}")
                    data = resp.json()
                return (data["choices"][0]["message"]["content"] or "").replace("\xa0", " ")
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return ""

    def invoke(self, prompt: str) -> AIMessage:
        return AIMessage(content=self._raw_call(prompt))

    def with_structured_output(self, schema: Type[BaseModel], **kwargs) -> _StructuredOpenRouter:
        return _StructuredOpenRouter(self, schema)
