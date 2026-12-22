"""Client for an OpenAI-compatible server (llama.cpp llama-server).

The server runs the base Qwen3 model with our LoRA adapter loaded. Each request
chooses the adapter scale: 1.0 = fine-tuned clause extractor, 0.0 = plain base
model (used for Q&A). One model in GPU memory serves both jobs.
"""
import os

import httpx

from .tracing import span

LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:8080/v1")


class LLM:
    def __init__(self, url: str = LLM_URL, timeout: float = 300.0):
        self.url = url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)

    def chat(self, messages: list[dict], adapter_scale: float = 1.0, max_tokens: int = 1024,
             temperature: float = 0.0) -> str:
        body = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "lora": [{"id": 0, "scale": adapter_scale}],
        }
        with span("llm.chat", kind="LLM", **{"llm.adapter_scale": adapter_scale,
                                             "input.value": messages[-1]["content"][-2000:]}) as s:
            r = self.client.post(f"{self.url}/chat/completions", json=body)
            r.raise_for_status()
            data = r.json()
            out = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})
            s.set_attribute("output.value", out)
            s.set_attribute("llm.token_count.prompt", usage.get("prompt_tokens", 0))
            s.set_attribute("llm.token_count.completion", usage.get("completion_tokens", 0))
            return out

    def healthy(self) -> bool:
        try:
            return self.client.get(self.url.removesuffix("/v1") + "/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False
