"""Coordinate-masked LoRA injection and adapter-only serialization."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from safety_kernel.artifacts import read_json, validate_persisted_mapping, write_json
from safety_kernel.intervention.masks import mask_digest
from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION


ADAPTER_WEIGHTS = "adapter.safetensors"
ADAPTER_METADATA = "adapter.json"
_CONFIG_FIELDS = {
    "epochs",
    "batch_size",
    "gradient_accumulation_steps",
    "learning_rate",
    "weight_decay",
    "max_length",
    "validation_fraction",
    "max_grad_norm",
}


class MaskedLoRALinear(nn.Module):
    """LoRA for selected output rows, with an identically zero off-mask delta."""

    def __init__(
        self,
        base: nn.Linear,
        selected_outputs: tuple[int, ...] | list[int],
        *,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("base must be torch.nn.Linear")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError("rank must be a positive integer")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
            raise ValueError("alpha must be positive")
        outputs = tuple(selected_outputs)
        if not outputs or len(set(outputs)) != len(outputs):
            raise ValueError("selected_outputs must be non-empty and unique")
        if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= base.out_features for index in outputs):
            raise ValueError("selected output coordinate is out of range")
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = float(alpha) / rank
        self.register_buffer(
            "selected_outputs",
            torch.tensor(outputs, dtype=torch.long, device=base.weight.device),
            persistent=False,
        )
        self.lora_A = nn.Parameter(base.weight.new_empty((rank, base.in_features)))
        self.lora_B = nn.Parameter(base.weight.new_zeros((len(outputs), rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.enabled = True

    @property
    def weight(self) -> nn.Parameter:
        return self.base.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.base.bias

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        output = self.base(value)
        if not self.enabled:
            return output
        selected_delta = F.linear(F.linear(value, self.lora_A), self.lora_B) * self.scale
        delta = output.new_zeros(output.shape)
        delta.index_copy_(-1, self.selected_outputs, selected_delta)
        return output + delta

    @contextmanager
    def disabled(self) -> Iterator["MaskedLoRALinear"]:
        previous = self.enabled
        self.enabled = False
        try:
            yield self
        finally:
            self.enabled = previous


@dataclass(frozen=True)
class AdapterSummary:
    target_modules: tuple[str, ...]
    selected_outputs: int
    trainable_parameters: int
    rank: int
    alpha: float


def _adapter_modules(model: nn.Module) -> dict[str, MaskedLoRALinear]:
    return {
        name: module
        for name, module in model.named_modules()
        if name and isinstance(module, MaskedLoRALinear)
    }


def inject_masked_lora(
    model: nn.Module, mask: CoordinateMask, *, rank: int, alpha: float
) -> AdapterSummary:
    if not isinstance(mask, CoordinateMask):
        raise TypeError("mask must be CoordinateMask")
    if _adapter_modules(model):
        raise ValueError("model already contains masked LoRA modules")
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError("alpha must be positive")
    named = dict(model.named_modules())
    replacements: list[tuple[str, nn.Module, str, nn.Linear, tuple[int, ...]]] = []
    for name, indices in mask.coordinates_by_module.items():
        module = named.get(name)
        if module is None:
            raise ValueError(f"coordinate mask references missing module: {name}")
        if not isinstance(module, nn.Linear):
            raise ValueError(f"coordinate mask target is not Linear: {name}")
        if not indices:
            raise ValueError(f"coordinate mask target has no selected outputs: {name}")
        if any(index >= module.out_features for index in indices):
            raise ValueError(f"coordinate index is out of range for {name}")
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if getattr(parent, child_name) is not module:
            raise ValueError(f"unable to resolve exact parent for module: {name}")
        replacements.append((name, parent, child_name, module, tuple(indices)))
    if not replacements:
        raise ValueError("coordinate mask contains no target modules")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for _, parent, child_name, module, indices in replacements:
        setattr(parent, child_name, MaskedLoRALinear(module, indices, rank=rank, alpha=alpha))
    adapters = _adapter_modules(model)
    return AdapterSummary(
        target_modules=tuple(sorted(adapters)),
        selected_outputs=sum(module.selected_outputs.numel() for module in adapters.values()),
        trainable_parameters=sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        rank=rank,
        alpha=float(alpha),
    )


@contextmanager
def disable_masked_lora(model: nn.Module) -> Iterator[None]:
    modules = tuple(_adapter_modules(model).values())
    previous = tuple(module.enabled for module in modules)
    for module in modules:
        module.enabled = False
    try:
        yield
    finally:
        for module, enabled in zip(modules, previous):
            module.enabled = enabled


def export_adapter_state(model: nn.Module) -> dict[str, torch.Tensor]:
    modules = _adapter_modules(model)
    if not modules:
        raise ValueError("model contains no masked LoRA modules")
    state: dict[str, torch.Tensor] = {}
    for name, module in sorted(modules.items()):
        state[f"{name}.lora_A"] = module.lora_A.detach().cpu().contiguous()
        state[f"{name}.lora_B"] = module.lora_B.detach().cpu().contiguous()
    return state


def load_adapter_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    modules = _adapter_modules(model)
    expected = {
        f"{name}.{parameter_name}"
        for name in modules
        for parameter_name in ("lora_A", "lora_B")
    }
    if set(state) != expected:
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        raise ValueError(f"adapter state keys mismatch; missing={missing}, unexpected={unexpected}")
    with torch.no_grad():
        for name, module in modules.items():
            for parameter_name in ("lora_A", "lora_B"):
                key = f"{name}.{parameter_name}"
                value = state[key]
                parameter = getattr(module, parameter_name)
                if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
                    raise ValueError(f"adapter tensor shape mismatch for {key}")
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


def _safe_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise TypeError("adapter config must be a mapping")
    unknown = set(config) - _CONFIG_FIELDS
    if unknown:
        raise ValueError(f"adapter config contains unsupported fields: {', '.join(sorted(unknown))}")
    result = dict(config)
    if any(not isinstance(value, (int, float, bool)) for value in result.values()):
        raise ValueError("adapter config values must be scalar hyperparameters")
    validate_persisted_mapping(result)
    return result


def _metadata(model: nn.Module, mask: CoordinateMask, config: Mapping[str, Any] | None) -> dict[str, Any]:
    modules = _adapter_modules(model)
    if tuple(sorted(modules)) != tuple(sorted(mask.coordinates_by_module)):
        raise ValueError("adapter modules do not match coordinate mask")
    ranks = {module.rank for module in modules.values()}
    alphas = {module.alpha for module in modules.values()}
    if len(ranks) != 1 or len(alphas) != 1:
        raise ValueError("all adapter modules must share rank and alpha")
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": mask.model_id,
        "model_revision": mask.model_revision,
        "mask_digest": mask_digest(mask),
        "rank": ranks.pop(),
        "alpha": alphas.pop(),
        "target_modules": sorted(modules),
        "selected_outputs": {
            name: module.selected_outputs.tolist() for name, module in sorted(modules.items())
        },
        "tensor_shapes": {
            key: list(value.shape) for key, value in export_adapter_state(model).items()
        },
        "config": _safe_config(config),
        "seed": mask.seed,
    }


def save_adapter(
    model: nn.Module,
    directory: str | os.PathLike[str],
    mask: CoordinateMask,
    *,
    config: Mapping[str, Any] | None = None,
) -> None:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    state = export_adapter_state(model)
    descriptor, temporary_name = tempfile.mkstemp(dir=target, prefix=".adapter.", suffix=".tmp")
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        save_file(state, str(temporary))
        os.replace(temporary, target / ADAPTER_WEIGHTS)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(target / ADAPTER_METADATA, _metadata(model, mask, config))


def load_adapter(
    model: nn.Module, directory: str | os.PathLike[str], mask: CoordinateMask
) -> AdapterSummary:
    target = Path(directory)
    metadata = read_json(target / ADAPTER_METADATA)
    required = {
        "schema_version", "model_id", "model_revision", "mask_digest", "rank", "alpha",
        "target_modules", "selected_outputs", "tensor_shapes", "config", "seed",
    }
    if not isinstance(metadata, Mapping) or set(metadata) != required:
        raise ValueError("invalid adapter metadata schema")
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError("adapter schema version is incompatible")
    if metadata["model_id"] != mask.model_id or metadata["model_revision"] != mask.model_revision:
        raise ValueError("adapter model is incompatible with coordinate mask")
    if metadata["mask_digest"] != mask_digest(mask):
        raise ValueError("adapter mask digest is incompatible")
    expected_modules = sorted(mask.coordinates_by_module)
    if metadata["target_modules"] != expected_modules:
        raise ValueError("adapter target module names are incompatible")
    expected_outputs = {name: list(mask.coordinates_by_module[name]) for name in expected_modules}
    if metadata["selected_outputs"] != expected_outputs:
        raise ValueError("adapter selected outputs are incompatible")
    rank, alpha = metadata["rank"], metadata["alpha"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("adapter rank is invalid")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or alpha <= 0:
        raise ValueError("adapter alpha is invalid")
    state = load_file(str(target / ADAPTER_WEIGHTS), device="cpu")
    actual_shapes = {key: list(value.shape) for key, value in state.items()}
    if actual_shapes != metadata["tensor_shapes"]:
        raise ValueError("adapter tensor shapes do not match metadata")
    named = dict(model.named_modules())
    expected_shapes: dict[str, list[int]] = {}
    for name, indices in mask.coordinates_by_module.items():
        module = named.get(name)
        if module is None:
            raise ValueError(f"coordinate mask references missing module: {name}")
        if not isinstance(module, nn.Linear):
            raise ValueError(f"coordinate mask target is not Linear: {name}")
        expected_shapes[f"{name}.lora_A"] = [rank, module.in_features]
        expected_shapes[f"{name}.lora_B"] = [len(indices), rank]
    if actual_shapes != expected_shapes:
        raise ValueError("adapter tensor shape is incompatible with target model")
    summary = inject_masked_lora(model, mask, rank=rank, alpha=alpha)
    load_adapter_state(model, state)
    return summary


__all__ = [
    "AdapterSummary",
    "MaskedLoRALinear",
    "disable_masked_lora",
    "export_adapter_state",
    "inject_masked_lora",
    "load_adapter",
    "load_adapter_state",
    "save_adapter",
]
