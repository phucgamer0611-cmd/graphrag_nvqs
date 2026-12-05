"""Gọi Ollama có giới hạn thử lại và bộ đếm lượt gọi."""

import time
from typing import Any

import httpx
import ollama

import config


class OllamaClient:
    def __init__(
        self,
        model: str = config.GENERATION_MODEL,
        host: str = config.OLLAMA_HOST,
        client: Any | None = None,
        max_retries: int = 2,
        retry_delay: float = 0.5,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries không được nhỏ hơn 0.")
        if retry_delay < 0:
            raise ValueError("retry_delay không được nhỏ hơn 0.")
        self.model = model
        self.host = host
        self.client = client or ollama.Client(host=host)
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.calls = 0

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.1,
        num_predict: int = 2048,
    ) -> str:
        if not messages:
            raise ValueError("Cần ít nhất một tin nhắn để gọi mô hình.")
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": config.CTX_TOKENS,
            },
            "think": False,
        }
        if json_mode:
            kwargs["format"] = "json"

        for attempt in range(self.max_retries + 1):
            self.calls += 1
            try:
                response = self.client.chat(**kwargs)
                message = response.get("message", {}) if isinstance(response, dict) else response.message
                content = message.get("content", "") if isinstance(message, dict) else message.content
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError(f"Ollama trả nội dung rỗng từ mô hình {self.model}.")
                return content.strip()
            except (httpx.TimeoutException, httpx.NetworkError, ollama.ResponseError) as error:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Không gọi được Ollama ({self.model}) tại {self.host} sau "
                        f"{self.calls} lượt gọi: {error}"
                    ) from error
                time.sleep(self.retry_delay * (2**attempt))
        raise RuntimeError("Luồng thử lại Ollama kết thúc ngoài dự kiến.")

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        num_predict: int = 2048,
    ) -> dict[str, Any]:
        from backend.indexing.extract import parse_json_object

        response = self.chat(
            messages,
            json_mode=True,
            temperature=temperature,
            num_predict=num_predict,
        )
        return parse_json_object(response)

    def list_models(self) -> list[str]:
        try:
            response = self.client.list()
        except (httpx.TimeoutException, httpx.NetworkError, ollama.ResponseError) as error:
            raise RuntimeError(f"Không lấy được danh sách mô hình Ollama tại {self.host}: {error}") from error
        models = response.get("models", []) if isinstance(response, dict) else response.models
        return [
            item.get("name", "") if isinstance(item, dict) else item.model
            for item in models
        ]
