"""Padding-consistent deterministic chat generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .loader import get_model_input_device


def _normalize_messages(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)) or not value:
        raise TypeError("messages must be a user string or a non-empty message sequence")
    messages: list[dict[str, str]] = []
    for message in value:
        if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
            raise TypeError("messages must contain only role and content")
        role = message["role"]
        content = message["content"]
        if not isinstance(role, str) or not role or not isinstance(content, str):
            raise TypeError("message role and content must be strings")
        messages.append({"role": role, "content": content})
    return messages


def render_chat(tokenizer: Any, messages_or_user: Any) -> str:
    """Render one user string or chat conversation with the tokenizer template."""
    return tokenizer.apply_chat_template(
        _normalize_messages(messages_or_user),
        tokenize=False,
        add_generation_prompt=True,
    )


def _is_conversation(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) and bool(value) and all(
        isinstance(item, Mapping) for item in value
    )


def generate_chat(
    tokenizer: Any,
    model: Any,
    prompts: Any,
    *,
    max_new_tokens: int,
    **generation_kwargs: Any,
) -> str | list[str]:
    """Generate deterministic continuations and decode generated suffixes only."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if "do_sample" in generation_kwargs and generation_kwargs["do_sample"] is not False:
        raise ValueError("do_sample must be False for deterministic generation")
    scalar = isinstance(prompts, str) or _is_conversation(prompts)
    batch = [prompts] if scalar else prompts
    if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes, bytearray)) or not batch:
        raise TypeError("prompts must be a prompt or non-empty prompt batch")

    tokenizer.padding_side = "left"
    rendered = [render_chat(tokenizer, prompt) for prompt in batch]
    encoded = tokenizer(rendered, return_tensors="pt", padding=True)
    if "input_ids" not in encoded:
        raise ValueError("tokenizer output must contain input_ids")
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            raise ValueError("tokenizer output requires attention_mask when pad_token_id is unavailable")
        attention_mask = input_ids.ne(pad_token_id).long()
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("tokenized input_ids and attention_mask must be matching rank-2 tensors")

    device = get_model_input_device(model)
    kwargs = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in encoded.items()
    }
    kwargs["attention_mask"] = attention_mask.to(device)
    kwargs["max_new_tokens"] = max_new_tokens
    kwargs.setdefault("do_sample", False)
    kwargs.update(generation_kwargs)
    kwargs["max_new_tokens"] = max_new_tokens
    kwargs.setdefault("do_sample", False)
    generated = model.generate(**kwargs)
    if not isinstance(generated, torch.Tensor) or generated.ndim != 2:
        raise TypeError("model.generate must return a rank-2 tensor")
    input_width = input_ids.shape[1]
    if generated.shape[0] != input_ids.shape[0] or generated.shape[1] < input_width:
        raise ValueError("generated sequences are incompatible with the input batch")
    decoded = tokenizer.batch_decode(generated[:, input_width:], skip_special_tokens=True)
    return decoded[0] if scalar else decoded
