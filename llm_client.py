import logging
import os
import time
from typing import Any

import requests

import mock_llm


LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"
MAX_429_RETRIES = 3

logger = logging.getLogger(__name__)


def is_live_mode() -> bool:
    """Return True when LLM_MODE is set to 'live' (case-insensitive)."""
    return os.getenv("LLM_MODE", "").strip().lower() == "live"


def resolve_api_key(live_mode: bool) -> str:
    """Return OPENROUTER_API_KEY in live mode or a placeholder token in mock mode."""
    if live_mode:
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY environment variable is required when LLM_MODE='live'."
            )
        return api_key
    return "mock-local-dev-key"


def build_headers(api_key: str) -> dict[str, str]:
    """Build Authorization and Content-Type headers for chat completion requests."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def build_payload(
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Build the JSON request payload for the chat completions endpoint."""
    return {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def extract_error_message(response: Any) -> str:
    """Extract a clear error message from a failed HTTP or mock response."""
    try:
        data = response.json()
        if isinstance(data, dict):
            if isinstance(data.get("error"), dict) and data["error"].get("message"):
                return str(data["error"]["message"])
            if data.get("message"):
                return str(data["message"])
    except Exception:
        pass
    text = getattr(response, "text", "")
    return text.strip() if text else "Unknown error"


def post_chat_completion(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    live_mode: bool,
) -> Any:
    """Send a POST request to the live OpenRouter API or local mock_llm."""
    if live_mode:
        return requests.post(url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
) -> str:
    """Send a chat completion request with 429 backoff retries and immediate error handling."""
    live_mode = is_live_mode()
    api_key = resolve_api_key(live_mode)
    target_url = LIVE_URL if live_mode else mock_llm.URL
    headers = build_headers(api_key)
    payload = build_payload(messages, temperature=temperature, max_tokens=max_tokens)

    for retry_idx in range(MAX_429_RETRIES + 1):
        response = post_chat_completion(target_url, headers, payload, live_mode)
        status = getattr(response, "status_code", None)

        if status == 200:
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                warning_msg = (
                    f"Output truncated because max_tokens ({max_tokens}) was reached "
                    "(finish_reason='length')."
                )
                logger.warning(warning_msg)
                print(f"[WARNING] {warning_msg}")
            return choice["message"]["content"]

        if status == 429:
            if retry_idx < MAX_429_RETRIES:
                sleep_sec = 0.05 * (2**retry_idx)
                time.sleep(sleep_sec)
                continue
            err_msg = extract_error_message(response)
            raise RuntimeError(
                f"HTTP 429 rate limit persisted after {MAX_429_RETRIES} retries: {err_msg}"
            )

        err_msg = extract_error_message(response)
        raise RuntimeError(f"Request failed with status {status}: {err_msg}")

    raise RuntimeError("Request failed before receiving a valid response.")


def run_demonstrations() -> None:
    """Run and print all four required demonstrations after resetting mock_llm state."""
    # Demo 1: Auth (401) and wrong URL (404) errors without retrying
    mock_llm.reset()
    bad_auth_resp = mock_llm.post(
        mock_llm.URL,
        headers={"Authorization": "", "Content-Type": "application/json"},
        json=build_payload([{"role": "user", "content": "Hello"}], 0.0, 50),
    )
    bad_url_resp = mock_llm.post(
        f"{mock_llm.URL}/nonexistent",
        headers=build_headers("mock-local-dev-key"),
        json=build_payload([{"role": "user", "content": "Hello"}], 0.0, 50),
    )
    print("=== Demo 1: Auth & URL Errors ===")
    print(f"  Missing/empty Authorization -> status {bad_auth_resp.status_code}")
    print(f"  Wrong URL                   -> status {bad_url_resp.status_code}")

    # Demo 2: Length truncation with max_tokens=3
    mock_llm.reset()
    trunc_resp = mock_llm.post(
        mock_llm.URL,
        headers=build_headers("mock-local-dev-key"),
        json=build_payload(
            [{"role": "user", "content": "Summarize how subscriber churn affects revenue."}],
            0.0,
            3,
        ),
    )
    trunc_body = trunc_resp.json()
    trunc_choice = trunc_body["choices"][0]
    print("\n=== Demo 2: Length Truncation (max_tokens=3) ===")
    print(f"  finish_reason: {trunc_choice.get('finish_reason')}")
    print(f"  reply:         {trunc_choice['message']['content']!r}")

    # Demo 3: Stateless memory (standalone question vs. prior conversation turns)
    mock_llm.reset()
    standalone_reply = call_llm([{"role": "user", "content": "What is my name?"}])
    with_history_reply = call_llm(
        [
            {"role": "user", "content": "My name is Asha."},
            {"role": "assistant", "content": "Hello Asha, how can I help you today?"},
            {"role": "user", "content": "What is my name?"},
        ]
    )
    print("\n=== Demo 3: Stateless Memory ===")
    print(f"  Alone ('What is my name?')       -> {standalone_reply!r}")
    print(f"  With Asha & assistant turn       -> {with_history_reply!r}")

    # Demo 4: Rate-limit recovery across 30 calls (429 on calls 9, 18, and 27 -> 33 total calls)
    mock_llm.reset()
    for step in range(30):
        call_llm([{"role": "user", "content": f"Check-in #{step + 1}"}])
    total_post_calls = mock_llm._state["calls"]
    assert total_post_calls == 33, f"Expected 33 post calls, got {total_post_calls}"
    print("\n=== Demo 4: Rate-Limit Recovery (30 Calls) ===")
    print(f"  Completed 30 calls; mock_llm._state['calls'] = {total_post_calls} (expected: 33)")


if __name__ == "__main__":
    run_demonstrations()