"""Generic model loading, module discovery, and generation helpers."""

from .generation import generate_chat, render_chat
from .loader import ModelSpec, get_model_input_device, load_hf_causal_lm, parse_dtype
from .module_resolver import (
    linear_output_dimension,
    resolve_linear_modules,
    validate_coordinate_mask,
)

__all__ = [
    "ModelSpec",
    "generate_chat",
    "get_model_input_device",
    "linear_output_dimension",
    "load_hf_causal_lm",
    "parse_dtype",
    "render_chat",
    "resolve_linear_modules",
    "validate_coordinate_mask",
]
