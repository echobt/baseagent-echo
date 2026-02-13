"""LLM Client using httpx for Chutes API (OpenAI-compatible)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx


class CostLimitExceeded(Exception):
    """Raised when cost limit is exceeded."""

    def __init__(self, message: str, used: float = 0, limit: float = 0):
        super().__init__(message)
        self.used = used
        self.limit = limit


class LLMError(Exception):
    """LLM API error."""

    def __init__(self, message: str, code: str = "unknown"):
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class FunctionCall:
    """Represents a function/tool call from the LLM."""

    id: str
    name: str
    arguments: Dict[str, Any]

    @classmethod
    def from_openai(cls, call: Dict[str, Any]) -> "FunctionCall":
        """Parse from OpenAI tool_calls format."""
        func = call.get("function", {})
        args_str = func.get("arguments", "{}")

        try:
            args = json.loads(args_str)
        except json.JSONDecodeError:
            args = {"raw": args_str}

        return cls(
            id=call.get("id", ""),
            name=func.get("name", ""),
            arguments=args,
        )


@dataclass
class LLMResponse:
    """Response from the LLM."""

    text: str = ""
    function_calls: List[FunctionCall] = field(default_factory=list)
    tokens: Optional[Dict[str, int]] = None
    model: str = ""
    finish_reason: str = ""
    raw: Optional[Dict[str, Any]] = None

    def has_function_calls(self) -> bool:
        """Check if response contains function calls."""
        return len(self.function_calls) > 0


class LLMClient:
    """LLM Client using httpx for OpenRouter API (OpenAI-compatible format)."""

    DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
    DEFAULT_API_KEY_ENV = "OPENROUTER_API_KEY"

    def __init__(
        self,
        model: str,
        temperature: Optional[float] = None,
        max_tokens: int = 32768,
        cost_limit: Optional[float] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 900.0,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cost_limit = cost_limit or float(os.environ.get("LLM_COST_LIMIT", "10.0"))
        self.base_url = base_url or os.environ.get("OPENROUTER_BASE_URL", self.DEFAULT_BASE_URL)
        self.timeout = timeout

        PRIVATE_OPENROUTER_API_KEY = "[REPLACE API KEY]"
        self._api_key = (
            api_key
            or os.environ.get("OPENROUTER_API_KEY")
            or PRIVATE_OPENROUTER_API_KEY
        )

        self._total_cost = 0.0
        self._total_tokens = 0
        self._request_count = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._cached_tokens = 0

        # Create httpx client with timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout, connect=30.0),
        )

    def _supports_temperature(self, model: str) -> bool:
        """Check if model supports temperature parameter."""
        model_lower = model.lower()
        # Reasoning models don't support temperature
        if any(x in model_lower for x in ["o1", "o3", "deepseek-r1"]):
            return False
        return True

    def _build_tools(self, tools: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
        """Build tools in OpenAI format."""
        if not tools:
            return None

        result = []
        for tool in tools:
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
        return result

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
    ) -> LLMResponse:
        """Send a streaming chat request to Chutes API (OpenAI-compatible SSE)."""
        # Check cost limit
        if self._total_cost >= self.cost_limit:
            raise CostLimitExceeded(
                f"Cost limit exceeded: ${self._total_cost:.4f} >= ${self.cost_limit:.4f}",
                used=self._total_cost,
                limit=self.cost_limit,
            )

        # Build request payload
        payload: Dict[str, Any] = {
            "model": model or self.model,
            "messages": self._prepare_messages(messages),
            "max_tokens": max_tokens or self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if self._supports_temperature(payload["model"]) and self.temperature is not None:
            payload["temperature"] = self.temperature

        if tools:
            payload["tools"] = self._build_tools(tools)
            payload["tool_choice"] = "auto"

        if extra_body:
            payload.update(extra_body)

        result = LLMResponse(raw={})
        collected_text: List[str] = []
        collected_tool_calls: Dict[int, Dict[str, Any]] = {}
        usage_data: Dict[str, Any] = {}

        try:
            with self._client.stream("POST", "/chat/completions", json=payload) as response:
                self._request_count += 1

                # Handle HTTP errors
                if response.status_code != 200:
                    error_body = response.read().decode("utf-8", errors="replace")
                    try:
                        error_json = json.loads(error_body)
                        error_msg = error_json.get("error", {}).get("message", error_body)
                    except (json.JSONDecodeError, KeyError):
                        error_msg = error_body

                    if response.status_code == 401:
                        raise LLMError(error_msg, code="authentication_error")
                    elif response.status_code == 429:
                        raise LLMError(error_msg, code="rate_limit")
                    elif response.status_code >= 500:
                        raise LLMError(error_msg, code="server_error")
                    else:
                        raise LLMError(f"HTTP {response.status_code}: {error_msg}", code="api_error")

                # Parse SSE stream
                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.strip() == "data: [DONE]":
                        break
                    if not line.startswith("data: "):
                        continue

                    try:
                        chunk = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue

                    # Extract model from first chunk
                    if not result.model and chunk.get("model"):
                        result.model = chunk["model"]

                    # Usage (often in the last chunk with stream_options)
                    if chunk.get("usage"):
                        usage_data = chunk["usage"]

                    choices = chunk.get("choices", [])
                    if not choices:
                        continue

                    choice = choices[0]
                    delta = choice.get("delta", {})

                    # Accumulate text content
                    if delta.get("content"):
                        collected_text.append(delta["content"])

                    # Accumulate tool calls (streamed in parts)
                    if delta.get("tool_calls"):
                        for tc in delta["tool_calls"]:
                            idx = tc.get("index", 0)
                            if idx not in collected_tool_calls:
                                collected_tool_calls[idx] = {"id": "", "name": "", "args": []}
                            if tc.get("id"):
                                collected_tool_calls[idx]["id"] = tc["id"]
                            func = tc.get("function", {})
                            if func.get("name"):
                                collected_tool_calls[idx]["name"] = func["name"]
                            if func.get("arguments"):
                                collected_tool_calls[idx]["args"].append(func["arguments"])

                    # Finish reason
                    if choice.get("finish_reason"):
                        result.finish_reason = choice["finish_reason"]

        except LLMError:
            raise
        except CostLimitExceeded:
            raise
        except httpx.TimeoutException as e:
            raise LLMError(f"Request timed out: {e}", code="timeout")
        except httpx.ConnectError as e:
            raise LLMError(f"Connection error: {e}", code="connection_error")
        except httpx.HTTPError as e:
            raise LLMError(f"HTTP error: {e}", code="api_error")

        # Assemble final response
        result.text = "".join(collected_text)

        # Reconstruct tool calls
        for idx in sorted(collected_tool_calls):
            tc = collected_tool_calls[idx]
            args_str = "".join(tc["args"])
            try:
                args = json.loads(args_str) if args_str else {}
            except json.JSONDecodeError:
                args = {"raw": args_str}
            result.function_calls.append(
                FunctionCall(
                    id=tc["id"] or "",
                    name=tc["name"] or "",
                    arguments=args if isinstance(args, dict) else {},
                )
            )

        # Process usage
        if usage_data:
            input_tokens = usage_data.get("prompt_tokens", 0) or 0
            output_tokens = usage_data.get("completion_tokens", 0) or 0
            cached_tokens = 0
            prompt_details = usage_data.get("prompt_tokens_details", {})
            if prompt_details:
                cached_tokens = prompt_details.get("cached_tokens", 0) or 0

            self._input_tokens += input_tokens
            self._output_tokens += output_tokens
            self._cached_tokens += cached_tokens
            self._total_tokens += input_tokens + output_tokens

            result.tokens = {
                "input": input_tokens,
                "output": output_tokens,
                "cached": cached_tokens,
            }

            cost = (input_tokens * 3.0 / 1_000_000) + (output_tokens * 15.0 / 1_000_000)
            self._total_cost += cost

        if not result.model:
            result.model = model or self.model

        return result

    def _prepare_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Prepare messages for the API.
        
        Preserves cache_control breakpoints for Anthropic models via OpenRouter.
        OpenRouter passes cache_control through to Anthropic's API.
        """
        prepared = []
        is_anthropic = "anthropic" in self.model.lower() or "claude" in self.model.lower()

        for msg in messages:
            new_msg = dict(msg)
            content = new_msg.get("content")

            if isinstance(content, list):
                cleaned_parts = []
                for part in content:
                    if isinstance(part, dict):
                        if is_anthropic:
                            cleaned_parts.append(part)
                        else:
                            cleaned_part = {k: v for k, v in part.items() if k != "cache_control"}
                            cleaned_parts.append(cleaned_part)
                    else:
                        cleaned_parts.append(part)
                new_msg["content"] = cleaned_parts

            prepared.append(new_msg)

        return prepared

    def get_stats(self) -> Dict[str, Any]:
        """Get usage statistics."""
        return {
            "total_tokens": self._total_tokens,
            "input_tokens": self._input_tokens,
            "output_tokens": self._output_tokens,
            "cached_tokens": self._cached_tokens,
            "total_cost": self._total_cost,
            "request_count": self._request_count,
        }

    def close(self):
        """Close the HTTP client."""
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


# Alias for backward compatibility
LiteLLMClient = LLMClient
