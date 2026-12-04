from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION
from safety_kernel.training.masked_lora import (
    MaskedLoRALinear,
    disable_masked_lora,
    inject_masked_lora,
    load_adapter,
    save_adapter,
)


def _mask(coordinates=None, *, model_id="acme/tiny"):
    return CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="training-test",
        config_sha256="0" * 64,
        seed=4,
        languages=("en",),
        selection_rule="intersection",
        coordinates_by_module=coordinates or {"block.proj": (1, 3)},
        model_id=model_id,
        model_revision="public-rev",
    )


class TinyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 3)
        self.block = nn.Module()
        self.block.proj = nn.Linear(3, 5)
        self.other = nn.Linear(5, 2)


def test_masked_linear_has_exact_zero_off_mask_delta_and_gradients():
    torch.manual_seed(1)
    layer = MaskedLoRALinear(nn.Linear(3, 5, bias=False), (1, 3), rank=2, alpha=4)
    assert layer.weight is layer.base.weight
    assert layer.in_features == 3 and layer.out_features == 5
    layer.lora_B.data.fill_(1)
    value = torch.randn(2, 4, 3, requires_grad=True)
    with layer.disabled():
        base = layer(value)
    output = layer(value)
    delta = output - base

    assert torch.equal(delta[..., (0, 2, 4)], torch.zeros_like(delta[..., (0, 2, 4)]))
    output[..., (0, 2, 4)].sum().backward(retain_graph=True)
    assert torch.equal(layer.lora_A.grad, torch.zeros_like(layer.lora_A.grad))
    assert torch.equal(layer.lora_B.grad, torch.zeros_like(layer.lora_B.grad))
    assert layer.base.weight.grad is None


def test_mask_indices_are_created_on_the_wrapped_linear_device():
    layer = MaskedLoRALinear(nn.Linear(3, 5, device="meta"), (1, 3), rank=2, alpha=4)
    assert layer.selected_outputs.device == layer.base.weight.device


def test_injection_is_strict_freezes_non_adapters_and_disable_restores_base_output():
    model = TinyNetwork()
    value = torch.randn(2, 3)
    base = model.block.proj(value).detach()
    summary = inject_masked_lora(model, _mask(), rank=2, alpha=2)

    assert summary.target_modules == ("block.proj",)
    assert isinstance(model.block.proj, MaskedLoRALinear)
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == {
        "block.proj.lora_A",
        "block.proj.lora_B",
    }
    with disable_masked_lora(model):
        assert torch.equal(model.block.proj(value), base)

    with pytest.raises(ValueError, match="missing module"):
        inject_masked_lora(TinyNetwork(), _mask({"missing": (0,)}), rank=2, alpha=2)


def test_adapter_safetensors_roundtrip_and_metadata_is_sanitized(tmp_path):
    model = TinyNetwork()
    mask = _mask()
    inject_masked_lora(model, mask, rank=2, alpha=3)
    model.block.proj.lora_A.data.fill_(0.25)
    model.block.proj.lora_B.data.fill_(0.5)
    save_adapter(model, tmp_path, mask, config={"learning_rate": 0.1})

    assert (tmp_path / "adapter.safetensors").is_file()
    metadata = json.loads((tmp_path / "adapter.json").read_text(encoding="utf-8"))
    assert metadata["model_id"] == "acme/tiny"
    assert metadata["target_modules"] == ["block.proj"]
    assert "learning_rate" in metadata["config"]
    serialized = json.dumps(metadata)
    assert str(tmp_path) not in serialized
    assert "question" not in serialized

    restored = TinyNetwork()
    load_adapter(restored, tmp_path, mask)
    assert torch.equal(restored.block.proj.lora_A, model.block.proj.lora_A)
    assert torch.equal(restored.block.proj.lora_B, model.block.proj.lora_B)

    with pytest.raises(ValueError, match="model|mask"):
        load_adapter(TinyNetwork(), tmp_path, _mask(model_id="other/model"))


def test_adapter_load_validates_tensor_shapes_before_mutating_model(tmp_path):
    trained = TinyNetwork()
    mask = _mask()
    inject_masked_lora(trained, mask, rank=2, alpha=3)
    save_adapter(trained, tmp_path, mask)
    save_file(
        {
            "block.proj.lora_A": torch.zeros(2, 3),
            "block.proj.lora_B": torch.zeros(1, 2),
        },
        str(tmp_path / "adapter.safetensors"),
    )
    target = TinyNetwork()

    with pytest.raises(ValueError, match="shape"):
        load_adapter(target, tmp_path, mask)
    assert isinstance(target.block.proj, nn.Linear)
