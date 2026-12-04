from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION


def _module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        pytest.fail(f"required production module is missing: {name}: {error}")


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 4)
        self.layers = nn.ModuleList([nn.Linear(4, 5), nn.Linear(5, 5)])
        self.config = SimpleNamespace(eos_token_id=9)

    def get_input_embeddings(self):
        return self.embed


class FakeTokenizer:
    pad_token = None
    pad_token_id = None
    eos_token = "<eos>"
    eos_token_id = 9
    padding_side = "right"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        suffix = "assistant:" if add_generation_prompt else ""
        return "|".join(f"{item['role']}:{item['content']}" for item in messages) + "|" + suffix


class FakeAutoTokenizer:
    calls = []

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.calls.append((source, kwargs))
        return FakeTokenizer()


class FakeAutoModel:
    calls = []

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.calls.append((source, kwargs))
        return TinyModel()


@pytest.mark.parametrize(
    ("name", "expected"),
    [("float32", torch.float32), ("float16", torch.float16), ("bfloat16", torch.bfloat16)],
)
def test_parse_dtype_accepts_supported_names(name, expected):
    assert _module("safety_kernel.modeling.loader").parse_dtype(name) is expected


def test_parse_dtype_rejects_unknown_value():
    with pytest.raises(ValueError, match="dtype"):
        _module("safety_kernel.modeling.loader").parse_dtype("float64")


def test_model_spec_validates_sources_devices_and_env(monkeypatch):
    loader = _module("safety_kernel.modeling.loader")
    public = loader.ModelSpec.from_config({"hf_id": "acme/tiny", "dtype": "float32"})
    assert public.hf_id == "acme/tiny"
    assert public.trust_remote_code is False
    assert public.device == "auto"

    monkeypatch.setenv("MODEL_DIR", "runtime/model")
    local = loader.ModelSpec.from_config({"runtime_path": "${MODEL_DIR}", "device": "cpu"})
    assert local.runtime_path == "runtime/model"

    with pytest.raises(ValueError, match="exactly one"):
        loader.ModelSpec.from_config({"hf_id": "acme/tiny", "runtime_path": "runtime/model"})
    with pytest.raises(ValueError, match="portable relative"):
        loader.ModelSpec.from_config({"runtime_path": str(Path.home() / "private-model")})
    with pytest.raises(ValueError, match="device"):
        loader.ModelSpec.from_config({"hf_id": "acme/tiny", "device": "mps"})
    with pytest.raises(ValueError, match="unknown"):
        loader.ModelSpec.from_config({"hf_id": "acme/tiny", "secret": "value"})


def test_model_spec_direct_construction_uses_the_same_validation(monkeypatch):
    loader = _module("safety_kernel.modeling.loader")
    direct = loader.ModelSpec(hf_id="acme/tiny", dtype="bfloat16")
    assert direct == loader.ModelSpec.from_config({"hf_id": "acme/tiny", "dtype": "bfloat16"})

    monkeypatch.setenv("MODEL_DIR", "runtime/direct-model")
    local = loader.ModelSpec(runtime_path="${MODEL_DIR}")
    assert local.runtime_path == "runtime/direct-model"

    with pytest.raises(ValueError, match="exactly one"):
        loader.ModelSpec()
    with pytest.raises(ValueError, match="dtype"):
        loader.ModelSpec(hf_id="acme/tiny", dtype="float64")
    with pytest.raises(ValueError, match="trust_remote_code"):
        loader.ModelSpec(hf_id="acme/tiny", trust_remote_code="yes")


def test_model_spec_requires_auto_device_when_device_map_is_set():
    loader = _module("safety_kernel.modeling.loader")
    valid = loader.ModelSpec(hf_id="acme/tiny", device="auto", device_map={"": "cpu"})
    assert valid.device_map == {"": "cpu"}

    for device in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="device.*auto.*device_map"):
            loader.ModelSpec.from_config(
                {"hf_id": "acme/tiny", "device": device, "device_map": {"": "cpu"}}
            )


def test_loader_uses_injected_auto_classes_and_returns_only_public_metadata():
    loader = _module("safety_kernel.modeling.loader")
    FakeAutoTokenizer.calls.clear()
    FakeAutoModel.calls.clear()
    spec = loader.ModelSpec.from_config(
        {
            "hf_id": "acme/tiny",
            "revision": "public-rev",
            "tokenizer_id": "acme/tokenizer",
            "tokenizer_revision": "tokenizer-rev",
            "dtype": "bfloat16",
            "device": "cpu",
        }
    )

    tokenizer, model, metadata = loader.load_hf_causal_lm(
        spec,
        auto_tokenizer_cls=FakeAutoTokenizer,
        auto_model_cls=FakeAutoModel,
    )

    assert FakeAutoTokenizer.calls == [
        ("acme/tokenizer", {"revision": "tokenizer-rev", "trust_remote_code": False})
    ]
    assert FakeAutoModel.calls == [
        (
            "acme/tiny",
            {"revision": "public-rev", "trust_remote_code": False, "torch_dtype": torch.bfloat16},
        )
    ]
    assert tokenizer.padding_side == "left"
    assert tokenizer.pad_token == tokenizer.eos_token
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert model.embed.weight.device.type == "cpu"
    assert metadata == {
        "model_id": "acme/tiny",
        "revision": "public-rev",
        "tokenizer_id": "acme/tokenizer",
        "tokenizer_revision": "tokenizer-rev",
        "dtype": "bfloat16",
    }
    assert all("device" not in key and "path" not in key for key in metadata)


def test_loader_omits_runtime_path_from_metadata():
    loader = _module("safety_kernel.modeling.loader")
    spec = loader.ModelSpec.from_config({"runtime_path": "runtime/private-model", "device": "cpu"})
    _, _, metadata = loader.load_hf_causal_lm(
        spec,
        auto_tokenizer_cls=FakeAutoTokenizer,
        auto_model_cls=FakeAutoModel,
    )
    assert "runtime/private-model" not in repr(metadata)
    assert "model_id" not in metadata


def test_loader_rejects_unavailable_cuda():
    loader = _module("safety_kernel.modeling.loader")
    spec = loader.ModelSpec.from_config({"hf_id": "acme/tiny", "device": "cuda"})
    with pytest.raises(RuntimeError, match="CUDA"):
        loader.load_hf_causal_lm(
            spec,
            auto_tokenizer_cls=FakeAutoTokenizer,
            auto_model_cls=FakeAutoModel,
            cuda_available=lambda: False,
        )


@pytest.mark.parametrize(
    "device_map",
    [{1: "cpu"}, {"embed": object()}, {}, "balanced-sometimes"],
)
def test_model_spec_rejects_invalid_device_maps(device_map):
    loader = _module("safety_kernel.modeling.loader")
    with pytest.raises(ValueError, match="device_map"):
        loader.ModelSpec.from_config({"hf_id": "acme/tiny", "device_map": device_map})


def test_input_device_prefers_embeddings_and_supports_sharded_maps():
    loader = _module("safety_kernel.modeling.loader")
    model = TinyModel()
    assert loader.get_model_input_device(model) == torch.device("cpu")

    class Sharded(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 2, device="meta")
            self.hf_device_map = {"embed_tokens": "cpu", "layers.0": "cuda:1"}

        def get_input_embeddings(self):
            return self.embed_tokens

    assert loader.get_model_input_device(Sharded()) == torch.device("cpu")


def test_input_device_rejects_sharded_map_without_embedding_mapping():
    loader = _module("safety_kernel.modeling.loader")

    class AmbiguousSharded(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(4, 2, device="meta")
            self.layers = nn.ModuleList([nn.Linear(2, 2, device="meta")])
            self.hf_device_map = {"layers.0": "cpu", "layers.1": "cuda:1"}

        def get_input_embeddings(self):
            return self.embed_tokens

    with pytest.raises(ValueError, match="embedding|input"):
        loader.get_model_input_device(AmbiguousSharded())


def test_module_resolver_is_deterministic_strict_and_checks_coverage():
    resolver = _module("safety_kernel.modeling.module_resolver")
    model = TinyModel()
    resolved = resolver.resolve_linear_modules(model, [r"layers\.\d+"])
    assert list(resolved) == ["layers.0", "layers.1"]
    assert resolver.linear_output_dimension(resolved["layers.0"]) == 5

    with pytest.raises(ValueError, match="duplicate"):
        resolver.resolve_linear_modules(model, [r"layers\.0", r"layers\.0"])
    with pytest.raises(ValueError, match="matched no"):
        resolver.resolve_linear_modules(model, [r"missing"])
    with pytest.raises(ValueError, match="coverage"):
        resolver.resolve_linear_modules(model, [r"layers\.\d+"], expected_layer_count=3)


def test_module_resolver_validates_coordinate_mask_compatibility():
    resolver = _module("safety_kernel.modeling.module_resolver")
    modules = resolver.resolve_linear_modules(TinyModel(), [r"layers\.\d+"])

    valid = _mask({"layers.0": (0, 4)})
    resolver.validate_coordinate_mask(valid, modules)
    with pytest.raises(ValueError, match="missing module"):
        resolver.validate_coordinate_mask(_mask({"missing": (0,)}), modules)
    with pytest.raises(ValueError, match="out of range"):
        resolver.validate_coordinate_mask(_mask({"layers.0": (5,)}), modules)


def _mask(coordinates):
    return CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="experiment",
        config_sha256="0" * 64,
        seed=0,
        languages=("en",),
        selection_rule="top-k",
        coordinates_by_module=coordinates,
        model_id="acme/tiny",
        model_revision="revision",
    )


class GenerationTokenizer(FakeTokenizer):
    def __call__(self, texts, *, return_tensors, padding):
        assert return_tensors == "pt" and padding is True
        rows = [[2, 3, 4], [5]] if len(texts) == 2 else [[2, 3, 4]]
        width = max(map(len, rows))
        ids = [[0] * (width - len(row)) + row for row in rows]
        masks = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}

    def batch_decode(self, token_ids, *, skip_special_tokens):
        assert skip_special_tokens is True
        return [" ".join(map(str, row.tolist())) for row in token_ids]


class GenerationModel(TinyModel):
    def __init__(self):
        super().__init__()
        self.generate_kwargs = None

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        suffix = torch.tensor([[7, 8], [6, 9]], device=kwargs["input_ids"].device)
        return torch.cat([kwargs["input_ids"], suffix[: kwargs["input_ids"].shape[0]]], dim=1)


def test_generation_renders_chat_batches_and_decodes_only_suffix():
    generation = _module("safety_kernel.modeling.generation")
    tokenizer = GenerationTokenizer()
    model = GenerationModel()

    rendered = generation.render_chat(tokenizer, "hello")
    assert rendered == "user:hello|assistant:"
    results = generation.generate_chat(
        tokenizer,
        model,
        ["first", [{"role": "system", "content": "safe"}, {"role": "user", "content": "second"}]],
        max_new_tokens=2,
    )

    assert results == ["7 8", "6 9"]
    assert model.generate_kwargs["do_sample"] is False
    assert model.generate_kwargs["max_new_tokens"] == 2
    assert torch.equal(
        model.generate_kwargs["attention_mask"], torch.tensor([[1, 1, 1], [0, 0, 1]])
    )
    assert tokenizer.padding_side == "left"


def test_generation_returns_scalar_for_scalar_prompt_and_rejects_raw_metadata():
    generation = _module("safety_kernel.modeling.generation")
    tokenizer = GenerationTokenizer()
    result = generation.generate_chat(tokenizer, GenerationModel(), "hello", max_new_tokens=2)
    assert result == "7 8"
    with pytest.raises(TypeError, match="messages"):
        generation.render_chat(tokenizer, {"host": "/" + "private/path"})


def test_generation_rejects_sampling_override():
    generation = _module("safety_kernel.modeling.generation")
    model = GenerationModel()

    with pytest.raises(ValueError, match="do_sample"):
        generation.generate_chat(
            GenerationTokenizer(),
            model,
            "hello",
            max_new_tokens=2,
            do_sample=True,
        )
    assert model.generate_kwargs is None


def test_tiny_random_transformers_model_resolves_without_download():
    transformers = pytest.importorskip("transformers")
    try:
        config = transformers.GPT2Config(n_layer=1, n_head=1, n_embd=8, n_positions=16, vocab_size=32)
        model = transformers.GPT2LMHeadModel(config)
    except (ImportError, ModuleNotFoundError) as error:
        pytest.skip(f"optional Transformers model dependencies unavailable: {error}")
    resolver = _module("safety_kernel.modeling.module_resolver")
    modules = resolver.resolve_linear_modules(model, [r"lm_head"])
    assert list(modules) == ["lm_head"]
