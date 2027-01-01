"""Lean LLM helper with Gemini -> Groq -> OpenRouter fallback and Pydantic structured output."""

from __future__ import annotations

import json
import os
import re
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else text


def call_structured(
    system_prompt: str,
    user_prompt: str,
    schema: type[T],
    temperature: float = 0.4,
) -> tuple[T, str]:
    """Call LLM and validate output against `schema`. Returns `(model_instance, provider_used)`."""
    errors: list[str] = []

    # 1. Gemini (Primary)
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
            resp = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            return schema.model_validate_json(resp.text), model_name
        except Exception as exc:
            errors.append(f"gemini: {exc}")

    # 2. Groq (Fast OpenAI-compatible fallback)
    groq_key = os.getenv("GROQ_API_KEY")
    schema_hint = json.dumps(schema.model_json_schema(), indent=2)
    json_user = (
        f"{user_prompt}\n\nReturn ONLY valid JSON matching this JSON Schema:\n{schema_hint}"
    )
    if groq_key:
        try:
            client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")
            resp = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
                temperature=temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json_user},
                ],
            )
            raw = _strip_json_fences(resp.choices[0].message.content or "{}")
            return schema.model_validate_json(raw), "groq-llama-3.3-70b"
        except Exception as exc:
            errors.append(f"groq: {exc}")

    # 3. OpenRouter (Secondary fallback)
    or_key = os.getenv("OPENROUTER_API_KEY")
    if or_key:
        try:
            client = OpenAI(api_key=or_key, base_url="https://openrouter.ai/api/v1")
            resp = client.chat.completions.create(
                model=os.getenv("OPENROUTER_MODEL", "google/gemini-3.5-flash-lite"),
                temperature=temperature,
                max_tokens=4096,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json_user},
                ],
            )
            raw = _strip_json_fences(resp.choices[0].message.content or "{}")
            return schema.model_validate_json(raw), "openrouter"
        except Exception as exc:
            errors.append(f"openrouter: {exc}")

    raise RuntimeError("All LLM providers failed: " + " | ".join(errors))


if __name__ == "__main__":
    class Ping(BaseModel):
        ok: bool
        note: str

    res, prov = call_structured("Respond concisely.", "Return ok=true and note='ready'.", Ping)
    print("Provider:", prov, "| Result:", res)
