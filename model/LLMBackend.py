from __future__ import annotations

import os
import re
import time
from threading import Lock

from openai import APIError, OpenAI


class LLMBackendError(Exception):
    """Raised when an LLM or embedding backend request fails."""


class LLMConfig:
    def __init__(self, config_dict: dict) -> None:
        self.llm_name = config_dict.get("llm_name", "Qwen/Qwen3.8-27B")
        self.max_out_tokens = config_dict.get("max_out_tokens", 16384)
        self.timeout = config_dict.get("timeout", 1200)
        self.temperature = config_dict.get("temperature", 0)
        self.enable_thinking = config_dict.get("enable_thinking", False)
        self.thinking_effort = config_dict.get("thinking_effort", "low")
        self.api_key = config_dict.get("api_key") or "EMPTY"
        self.base_url = (
            config_dict.get("base_url")
            or os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8004/v1")
        )


class VLLMLLM:
    """OpenAI-compatible vLLM client with token accounting."""

    def __init__(self, llm_config: LLMConfig) -> None:
        self.config = llm_config
        self.llm_name = llm_config.llm_name
        self.client = OpenAI(
            api_key=llm_config.api_key,
            base_url=llm_config.base_url,
            timeout=llm_config.timeout,
        )
        self._usage_lock = Lock()
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._reasoning_tokens = 0

    def __call__(self, prompt: str, system_prompt: str | None = None) -> str:
        return self.run(prompt, system_prompt)

    def take_usage(self) -> dict[str, int]:
        """Return accumulated token counts and reset them atomically."""
        with self._usage_lock:
            prompt_tokens = self._prompt_tokens
            completion_tokens = self._completion_tokens
            reasoning_tokens = self._reasoning_tokens
            self._prompt_tokens = 0
            self._completion_tokens = 0
            self._reasoning_tokens = 0

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": prompt_tokens + completion_tokens + reasoning_tokens,
        }

    def run(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        json_object: bool = False,
        response_format: dict | None = None,
        max_out_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if json_object:
            if response_format is not None:
                raise ValueError("Use either json_object=True or response_format, not both")
            response_format = {"type": "json_object"}

        config = self.config
        if max_out_tokens is None:
            max_out_tokens = config.max_out_tokens
        if temperature is None:
            temperature = config.temperature

        kwargs = {
            "model": self.llm_name,
            "messages": [
                {"role": "system", "content": system_prompt or "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": config.enable_thinking},
            },
        }
        if max_out_tokens is not None:
            kwargs["max_completion_tokens"] = max_out_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature
        # for Qwen3.8, high thinking effort is handled differently
        if config.enable_thinking and config.thinking_effort not in (None, "high"):
            kwargs["reasoning_effort"] = config.thinking_effort
        if response_format is not None:
            kwargs["response_format"] = response_format

        max_attempts = 3
        retry_delay = 60
        retriable_keywords = (
            "rate limit", "rate_limit", "ratelimit",
            "too many requests", "quota", "throttl",
            "timed out", "timeout",
            "503", "502", "504",
            "connection", "refused",
        )

        for attempt in range(max_attempts):
            try:
                response = self.client.chat.completions.create(**kwargs)
                message = response.choices[0].message
                content = (message.content or "").strip()
                usage = response.usage

                details = getattr(usage, "completion_tokens_details", None)
                reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0

                # Strip inline <think> tags when the server does not split reasoning out.
                thinking = (
                    getattr(message, "reasoning_content", None)
                    or getattr(message, "reasoning", None)
                )
                if not thinking:
                    match = re.search(r"<think>(.*?)</think>\s*", content, flags=re.DOTALL)
                    if match:
                        thinking = match.group(1).strip()
                        content = (content[:match.start()] + content[match.end():]).strip()

                if thinking and not content:
                    print(
                        f"[LLM] {self.llm_name}: {usage.completion_tokens} output tokens spent thinking, "
                        f"no answer left (cap {max_out_tokens})"
                    )

                with self._usage_lock:
                    self._prompt_tokens += usage.prompt_tokens
                    self._completion_tokens += usage.completion_tokens - reasoning_tokens
                    self._reasoning_tokens += reasoning_tokens

                return content

            except Exception as exc:
                error_message = str(exc).lower()
                is_retriable = any(keyword in error_message for keyword in retriable_keywords)

                if not is_retriable:
                    if isinstance(exc, APIError):
                        raise LLMBackendError(f"vLLM request failed: {exc}") from exc
                    raise

                if attempt < max_attempts - 1:
                    print(
                        f"[vLLM] {exc} (Attempt {attempt + 1}/{max_attempts}). "
                        f"Retrying in {retry_delay}s..."
                    )
                    time.sleep(retry_delay)
                else:
                    print(f"[vLLM] Max retries reached. Error: {exc}")
                    raise LLMBackendError(
                        f"vLLM transient failure after {max_attempts} attempts: {exc}"
                    ) from exc


def get_llm_backend(llm_config: LLMConfig) -> VLLMLLM:
    return VLLMLLM(llm_config)
