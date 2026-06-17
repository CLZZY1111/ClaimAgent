"""LLM / Embedding 客户端。

用 OpenAI SDK 指向 DashScope 兼容端点——换成 Groq / OpenAI 只需改 .env。
对外暴露两个能力：
  - parse_json(): 强制结构化输出 + Pydantic 校验 + 一次重试（不盲信模型）
  - embed():      文本向量化，供 FAISS 检索
"""

from __future__ import annotations

import json
from typing import Type, TypeVar

import numpy as np
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import settings

_client = OpenAI(api_key=settings.dashscope_api_key, base_url=settings.dashscope_api_base)

T = TypeVar("T", bound=BaseModel)


def parse_json(system: str, user: str, schema: Type[T], *, max_retries: int = 1) -> T:
    """让 LLM 产出 JSON 并解析进 schema。校验失败则带错误信息重试。"""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        resp = _client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        try:
            return schema.model_validate_json(content)
        except (ValidationError, json.JSONDecodeError) as e:
            last_err = e
            # 把上一次的非法输出和错误回灌给模型，要求修正
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {
                    "role": "user",
                    "content": f"输出不符合要求：{e}. 请严格按 schema 重新输出合法 JSON。",
                }
            )

    raise ValueError(f"LLM 输出在 {max_retries + 1} 次尝试后仍无法解析: {last_err}")


def embed(texts: list[str]) -> np.ndarray:
    """返回 L2 归一化后的向量矩阵（配合内积索引 = 余弦相似度）。"""

    resp = _client.embeddings.create(model=settings.embedding_model, input=texts)
    vecs = np.array([d.embedding for d in resp.data], dtype="float32")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms
