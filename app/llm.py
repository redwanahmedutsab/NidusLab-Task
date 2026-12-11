"""LLM access. Pick a provider with LLM_PROVIDER (gemini | groq | anthropic). Keys come from env."""
import json
import os
import re
import time

import httpx


class LLMError(RuntimeError):
    pass


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError("the model did not return valid JSON")


def _post(*args, **kwargs):
    """httpx.post that retries when the API is busy (429/5xx): waits 2, 4, 8 seconds."""
    for attempt in range(4):
        r = httpx.post(*args, **kwargs)
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            time.sleep(2 * 2 ** attempt)
            continue
        return r
    return r


def call_llm(system: str, user: str, timeout: float = 45.0) -> dict:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    try:
        if provider == "gemini":
            key = os.environ["GEMINI_API_KEY"]
            model = os.getenv("LLM_MODEL", "gemini-3.5-flash")
            r = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                           headers={"x-goog-api-key": key}, timeout=timeout,
                           json={"systemInstruction": {"parts": [{"text": system}]},
                                 "contents": [{"role": "user", "parts": [{"text": user}]}],
                                 "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
            r.raise_for_status()
            text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        elif provider == "groq":
            key = os.environ["GROQ_API_KEY"]
            r = _post("https://api.groq.com/openai/v1/chat/completions",
                           headers={"Authorization": f"Bearer {key}"}, timeout=timeout,
                           json={"model": os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"), "temperature": 0,
                                 "response_format": {"type": "json_object"},
                                 "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
        elif provider == "anthropic":
            key = os.environ["ANTHROPIC_API_KEY"]
            r = _post("https://api.anthropic.com/v1/messages", timeout=timeout,
                           headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                           json={"model": os.getenv("LLM_MODEL", "claude-haiku-4-5"), "max_tokens": 1000,
                                 "temperature": 0, "system": system,
                                 "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            text = r.json()["content"][0]["text"]
        else:
            raise LLMError(f"unknown LLM_PROVIDER '{provider}'")
    except KeyError as e:
        raise LLMError(f"missing environment variable {e}")
    except (httpx.HTTPError, ValueError, IndexError) as e:
        raise LLMError(f"LLM request failed: {type(e).__name__}: {e}")
    return _extract_json(text)
