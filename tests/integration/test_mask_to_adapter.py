from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION
from safety_kernel.training.dataset import SFTRecord
from safety_kernel.training.masked_lora import MaskedLoRALinear
from safety_kernel.training.trainer import SFTTrainingConfig, train_masked_lora


class TinyTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False, **kwargs):
        tokens = [1]
        mask = [0]
        for message in messages:
            content = [2 + ord(char) % 5 for char in message["content"]]
            tokens += [7 if message["role"] == "assistant" else 6, *content]
            mask += [0, *([1] * len(content) if message["role"] == "assistant" else [0] * len(content))]
        if add_generation_prompt:
            tokens.append(7)
            mask.append(0)
        if not tokenize:
            return " ".join(map(str, tokens))
        if kwargs.get("return_dict"):
            return {"input_ids": tokens, "assistant_masks": mask}
        return tokens


class TinyCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.proj = nn.Linear(4, 8, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.proj(self.embed(input_ids))
        loss = nn.functional.cross_entropy(
            logits[..., :-1, :].reshape(-1, logits.shape[-1]),
            labels[..., 1:].reshape(-1),
            ignore_index=-100,
        )
        return SimpleNamespace(loss=loss, logits=logits)


def _mask():
    return CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="train",
        config_sha256="0" * 64,
        seed=3,
        languages=("en",),
        selection_rule="intersection",
        coordinates_by_module={"proj": (2, 3)},
        model_id="acme/tiny",
        model_revision="rev",
    )


def _records():
    return [
        SFTRecord(str(index), str(index), "en", prompt="q", response=response)
        for index, response in enumerate(("aa", "bb", "cc"))
    ]


def test_real_sft_loop_handles_final_partial_accumulation_and_writes_only_adapters(tmp_path, monkeypatch):
    model = TinyCausalLM()
    initial = model.proj.weight.detach().clone()
    gradient_divisors = []

    original_step = torch.optim.AdamW.step

    def recording_step(optimizer, *args, **kwargs):
        trainable = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        gradient_divisors.append(tuple(parameter.grad.detach().clone() for parameter in trainable))
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", recording_step)
    summary = train_masked_lora(
        model,
        TinyTokenizer(),
        _records(),
        SFTTrainingConfig(
            epochs=1,
            batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=0.01,
            max_length=16,
            validation_fraction=0,
            seed=3,
            output_dir=tmp_path,
        ),
        _mask(),
    )

    assert summary.optimizer_steps == 2
    assert summary.train_examples == 3
    assert len(gradient_divisors) == 2
    assert isinstance(model.proj, MaskedLoRALinear)
    assert torch.equal(model.proj.base.weight, initial)
    assert (tmp_path / "final" / "adapter.safetensors").is_file()
    assert not any(path.name.startswith("optimizer") for path in tmp_path.rglob("*"))
    assert "tmp_path" not in repr(summary)


def test_tiny_random_transformers_model_trains_without_download(tmp_path):
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except (ImportError, ModuleNotFoundError):
        return
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=1, n_embd=8, n_positions=16, vocab_size=8))
    mask = _mask()
    mask = CoordinateMask(**{**mask.to_dict(), "coordinates_by_module": {"lm_head": [2, 3]}})
    summary = train_masked_lora(
        model,
        TinyTokenizer(),
        _records()[:1],
        SFTTrainingConfig(epochs=1, batch_size=1, max_length=16, validation_fraction=0, output_dir=tmp_path),
        mask,
    )
    assert summary.optimizer_steps == 1
