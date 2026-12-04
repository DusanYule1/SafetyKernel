"""Portable Hugging Face causal language model loading."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any, Callable, Mapping

import torch

from safety_kernel.config import ConfigError, require_portable_reference


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_MODEL_FIELDS = {
    "hf_id",
    "runtime_path",
    "revision",
    "tokenizer_id",
    "tokenizer_revision",
    "trust_remote_code",
    "dtype",
    "device",
    "device_map",
}
_DEVICE_MAP_PRESETS = {"auto", "balanced", "balanced_low_0", "sequential"}
_DEVICE_MAP_TARGET = re.compile(r"^(?:cpu|disk|cuda(?::\d+)?)$")


def parse_dtype(value: str) -> torch.dtype:
    """Resolve a supported configuration dtype."""
    try:
        return _DTYPES[value]
    except (KeyError, TypeError) as error:
        raise ValueError(f"dtype must be one of: {', '.join(_DTYPES)}") from error


def _public_identifier(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty public identifier")
    try:
        require_portable_reference(value, label=label)
    except ConfigError as error:
        raise ValueError(f"{label} must be a portable public identifier") from error
    if value.startswith(".") or "${" in value:
        raise ValueError(f"{label} must be a public identifier")
    return value


def _runtime_path(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("runtime_path must be a non-empty portable relative path")

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ValueError(f"environment variable {name} is not defined")
        return os.environ[name]

    expanded = _ENV_REFERENCE.sub(replace, value)
    try:
        require_portable_reference(expanded, label="runtime_path")
    except ConfigError as error:
        raise ValueError("runtime_path must be a portable relative path") from error
    if not expanded or "$" in expanded:
        raise ValueError("runtime_path must be a portable relative path")
    return expanded


def _validate_device_map(value: Any) -> None:
    if isinstance(value, str):
        if value not in _DEVICE_MAP_PRESETS:
            raise ValueError("device_map string must be a supported Transformers preset")
        return
    if not isinstance(value, Mapping) or not value:
        raise ValueError("device_map must be a supported preset or non-empty mapping")
    for module, target in value.items():
        if not isinstance(module, str):
            raise ValueError("device_map module names must be strings")
        if isinstance(target, bool):
            raise ValueError("device_map targets must be device strings or nonnegative CUDA indices")
        if isinstance(target, int):
            if target < 0:
                raise ValueError("device_map CUDA indices must be nonnegative")
            continue
        if isinstance(target, torch.device):
            target = str(target)
        if not isinstance(target, str) or not _DEVICE_MAP_TARGET.fullmatch(target):
            raise ValueError("device_map contains an unsupported device target")


@dataclass(frozen=True)
class ModelSpec:
    """Validated public model configuration plus an optional runtime-only path."""

    hf_id: str | None = None
    runtime_path: str | None = None
    revision: str | None = None
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    trust_remote_code: bool = False
    dtype: str = "float32"
    device: str = "auto"
    device_map: Any = None

    def __post_init__(self) -> None:
        if (self.hf_id is None) == (self.runtime_path is None):
            raise ValueError("exactly one of hf_id or runtime_path is required")
        if self.hf_id is not None:
            object.__setattr__(self, "hf_id", _public_identifier(self.hf_id, "hf_id"))
        if self.runtime_path is not None:
            object.__setattr__(self, "runtime_path", _runtime_path(self.runtime_path))
        if self.revision is not None:
            object.__setattr__(self, "revision", _public_identifier(self.revision, "revision"))
        if self.tokenizer_id is not None:
            object.__setattr__(self, "tokenizer_id", _public_identifier(self.tokenizer_id, "tokenizer_id"))
        if self.tokenizer_revision is not None:
            object.__setattr__(
                self,
                "tokenizer_revision",
                _public_identifier(self.tokenizer_revision, "tokenizer_revision"),
            )
        if not isinstance(self.trust_remote_code, bool):
            raise ValueError("trust_remote_code must be a boolean")
        parse_dtype(self.dtype)
        if not isinstance(self.device, str) or self.device not in {"cpu", "cuda", "auto"}:
            raise ValueError("device must be one of: cpu, cuda, auto")
        if self.device_map is not None:
            _validate_device_map(self.device_map)
            if self.device != "auto":
                raise ValueError("device must be 'auto' when device_map is set")

    @classmethod
    def from_config(cls, values: Mapping[str, Any]) -> "ModelSpec":
        if not isinstance(values, Mapping):
            raise ValueError("model configuration must be a mapping")
        unknown = set(values) - _MODEL_FIELDS
        if unknown:
            raise ValueError(f"unknown model fields: {', '.join(sorted(unknown))}")
        return cls(**dict(values))


def _mapped_device(value: Any) -> torch.device | None:
    if isinstance(value, int):
        return torch.device(f"cuda:{value}")
    if isinstance(value, torch.device):
        return value if value.type != "meta" else None
    if isinstance(value, str) and value not in {"disk", "meta"}:
        try:
            return torch.device(value)
        except (RuntimeError, ValueError):
            return None
    return None


def get_model_input_device(model: Any) -> torch.device:
    """Return the device expected by a model's input/embedding module."""
    embedding = None
    get_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_embeddings):
        embedding = get_embeddings()
        if embedding is not None:
            for parameter in embedding.parameters():
                if parameter.device.type != "meta":
                    return parameter.device

    device_map = getattr(model, "hf_device_map", None)
    if isinstance(device_map, Mapping):
        embedding_name = None
        if embedding is not None and hasattr(model, "named_modules"):
            embedding_name = next(
                (name for name, module in model.named_modules() if module is embedding),
                None,
            )
        if embedding_name is not None:
            candidates = sorted(
                (
                    (len(name), value)
                    for name, value in device_map.items()
                    if name == "" or embedding_name == name or embedding_name.startswith(f"{name}.")
                ),
                reverse=True,
            )
            for _, value in candidates:
                device = _mapped_device(value)
                if device is not None:
                    return device

    raise ValueError("unable to determine model input device from an embedding/input module mapping")


def load_hf_causal_lm(
    spec: ModelSpec,
    *,
    auto_tokenizer_cls: Any = None,
    auto_model_cls: Any = None,
    cuda_available: Callable[[], bool] = torch.cuda.is_available,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load a tokenizer/model pair and return path-free public metadata."""
    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec")
    if spec.device == "cuda" and not cuda_available():
        raise RuntimeError("CUDA was requested but is not available")
    if auto_tokenizer_cls is None or auto_model_cls is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        auto_tokenizer_cls = auto_tokenizer_cls or AutoTokenizer
        auto_model_cls = auto_model_cls or AutoModelForCausalLM

    source = spec.hf_id or spec.runtime_path
    tokenizer_source = spec.tokenizer_id or source
    tokenizer_kwargs = {"trust_remote_code": spec.trust_remote_code}
    tokenizer_revision = spec.tokenizer_revision or (spec.revision if spec.tokenizer_id is None else None)
    if tokenizer_revision is not None:
        tokenizer_kwargs["revision"] = tokenizer_revision
    model_kwargs = {
        "trust_remote_code": spec.trust_remote_code,
        "torch_dtype": parse_dtype(spec.dtype),
    }
    if spec.revision is not None:
        model_kwargs["revision"] = spec.revision
    if spec.device_map is not None:
        model_kwargs["device_map"] = spec.device_map

    tokenizer = auto_tokenizer_cls.from_pretrained(tokenizer_source, **tokenizer_kwargs)
    model = auto_model_cls.from_pretrained(source, **model_kwargs)
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token", None) is None:
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif getattr(tokenizer, "eos_token_id", None) is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        elif getattr(getattr(model, "config", None), "eos_token_id", None) is not None:
            tokenizer.pad_token_id = model.config.eos_token_id
        else:
            raise ValueError("tokenizer requires a pad token or EOS fallback")
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if spec.device_map is None:
        target = spec.device
        if target == "auto":
            target = "cuda" if cuda_available() else "cpu"
        model.to(torch.device(target))
    if hasattr(model, "eval"):
        model.eval()

    metadata: dict[str, Any] = {"dtype": spec.dtype}
    if spec.hf_id is not None:
        metadata["model_id"] = spec.hf_id
    if spec.revision is not None:
        metadata["revision"] = spec.revision
    if spec.tokenizer_id is not None:
        metadata["tokenizer_id"] = spec.tokenizer_id
    if spec.tokenizer_revision is not None:
        metadata["tokenizer_revision"] = spec.tokenizer_revision
    return tokenizer, model, metadata
