from __future__ import annotations

import importlib

import pytest
import torch
from torch import nn


def _module(name: str):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        pytest.fail(f"required production module is missing: {name}: {error}")


def test_streaming_moments_uses_float64_population_statistics():
    statistics = _module("safety_kernel.discovery.statistics")
    moments = statistics.StreamingMoments()
    moments.update(torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16))
    moments.update(torch.tensor([[5.0, 8.0]]))

    assert moments.count == 3
    assert moments.mean.dtype == torch.float64
    assert moments.mean.device.type == "cpu"
    assert torch.allclose(moments.mean, torch.tensor([3.0, 14.0 / 3], dtype=torch.float64))
    expected_variance = torch.tensor([8.0 / 3, 56.0 / 9], dtype=torch.float64)
    assert torch.allclose(moments.variance, expected_variance)
    assert torch.allclose(moments.std, expected_variance.sqrt())


def test_streaming_moments_merge_and_serialization_match_direct_update():
    statistics = _module("safety_kernel.discovery.statistics")
    left = statistics.StreamingMoments()
    right = statistics.StreamingMoments()
    left.update(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    right.update(torch.tensor([[5.0, 6.0]]))
    left.merge(right)

    direct = statistics.StreamingMoments()
    direct.update(torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    assert left.count == direct.count
    assert torch.equal(left.mean, direct.mean)
    assert torch.equal(left.m2, direct.m2)
    aggregate = left.to_dict()
    assert set(aggregate) == {"count", "mean", "m2"}
    assert statistics.StreamingMoments.from_dict(aggregate).to_dict() == aggregate
    assert "activations" not in repr(aggregate)


def test_streaming_moments_is_stable_for_large_offsets_and_merge():
    statistics = _module("safety_kernel.discovery.statistics")
    values = torch.tensor([[1e12 - 1], [1e12], [1e12 + 1]], dtype=torch.float64)
    direct = statistics.StreamingMoments()
    direct.update(values)
    left = statistics.StreamingMoments()
    right = statistics.StreamingMoments()
    left.update(values[:2])
    right.update(values[2:])
    left.merge(right)

    expected = torch.tensor([2.0 / 3.0], dtype=torch.float64)
    assert torch.allclose(direct.variance, expected, rtol=0, atol=1e-12)
    assert torch.allclose(left.variance, expected, rtol=0, atol=1e-12)
    assert torch.equal(left.mean, direct.mean)


def test_streaming_moments_rejects_invalid_shapes_and_widths():
    statistics = _module("safety_kernel.discovery.statistics")
    moments = statistics.StreamingMoments()
    with pytest.raises(ValueError, match="rank-2"):
        moments.update(torch.ones(2, 3, 4))
    moments.update(torch.ones(1, 3))
    with pytest.raises(ValueError, match="width"):
        moments.update(torch.ones(1, 4))
    with pytest.raises(ValueError, match="width"):
        moments.merge(statistics.StreamingMoments(width=4))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_streaming_moments_rejects_nonfinite_update_without_mutation(invalid):
    statistics = _module("safety_kernel.discovery.statistics")
    moments = statistics.StreamingMoments()
    moments.update(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    before = moments.to_dict()

    with pytest.raises(ValueError, match="finite"):
        moments.update(torch.tensor([[5.0, invalid]]))

    assert moments.to_dict() == before


def test_streaming_moments_nonfinite_first_update_does_not_infer_width():
    statistics = _module("safety_kernel.discovery.statistics")
    moments = statistics.StreamingMoments()

    with pytest.raises(ValueError, match="finite"):
        moments.update(torch.tensor([[float("nan"), 1.0, 2.0]]))

    assert moments.width is None
    assert moments.to_dict() == {"count": 0, "mean": [], "m2": []}


@pytest.mark.parametrize(
    "aggregate",
    [
        {"count": -1, "mean": [0.0], "m2": [0.0]},
        {"count": 0, "mean": [1.0], "m2": [0.0]},
        {"count": 0, "mean": [0.0], "m2": [1.0]},
        {"count": 1, "mean": [float("nan")], "m2": [0.0]},
        {"count": 1, "mean": [0.0, 1.0], "m2": [0.0]},
        {"count": 2, "mean": [0.0], "m2": [-1.0]},
        {"count": 1, "mean": [0.0], "m2": [1.0]},
        {"count": 2, "mean": [[0.0]], "m2": [[0.0]]},
    ],
)
def test_streaming_moments_rejects_invalid_serialized_invariants(aggregate):
    statistics = _module("safety_kernel.discovery.statistics")
    with pytest.raises(ValueError):
        statistics.StreamingMoments.from_dict(aggregate)


def test_streaming_moments_round_trips_valid_zero_count_state():
    statistics = _module("safety_kernel.discovery.statistics")
    empty = statistics.StreamingMoments(width=2)
    aggregate = empty.to_dict()
    assert aggregate == {"count": 0, "mean": [0.0, 0.0], "m2": [0.0, 0.0]}
    restored = statistics.StreamingMoments.from_dict(aggregate)
    assert restored.count == 0
    assert restored.width == 2
    with pytest.raises(ValueError, match="no observations"):
        _ = restored.mean


def test_masked_token_mean_excludes_padding_values():
    hooks = _module("safety_kernel.discovery.hooks")
    activations = torch.tensor(
        [
            [[1000.0, 1000.0], [2.0, 4.0], [4.0, 8.0]],
            [[3.0, 9.0], [9999.0, 9999.0], [9999.0, 9999.0]],
        ]
    )
    attention_mask = torch.tensor([[0, 1, 1], [1, 0, 0]])
    means = hooks.masked_token_mean(activations, attention_mask)
    assert torch.equal(means, torch.tensor([[3.0, 6.0], [3.0, 9.0]]))


def test_masked_token_mean_avoids_fp16_reduction_overflow():
    hooks = _module("safety_kernel.discovery.hooks")
    activations = torch.full((1, 70_000, 1), 2.0, dtype=torch.float16)
    result = hooks.masked_token_mean(activations, torch.ones(1, 70_000))
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all()
    assert torch.equal(result, torch.tensor([[2.0]]))


def test_masked_token_mean_validates_dimensions_and_nonempty_rows():
    hooks = _module("safety_kernel.discovery.hooks")
    with pytest.raises(ValueError, match="rank-3"):
        hooks.masked_token_mean(torch.ones(2, 3), torch.ones(2, 3))
    with pytest.raises(ValueError, match="shape"):
        hooks.masked_token_mean(torch.ones(2, 3, 4), torch.ones(2, 2))
    with pytest.raises(ValueError, match="at least one"):
        hooks.masked_token_mean(torch.ones(1, 2, 3), torch.zeros(1, 2))


class HookModel(nn.Module):
    def __init__(self, *, fail=False, rank4=False):
        super().__init__()
        class Rank4Linear(nn.Linear):
            def forward(inner_self, value):
                output = super().forward(value)
                return output.unsqueeze(0) if rank4 else output

        self.target = Rank4Linear(2, 3, bias=False)
        self.fail = fail
        self.rank4 = rank4
        with torch.no_grad():
            self.target.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))

    def get_input_embeddings(self):
        return self.target

    def forward(self, input_ids, attention_mask):
        output = self.target(input_ids.float())
        if self.fail:
            raise RuntimeError("synthetic forward failure")
        return output


def _batches(padded_value=5000.0):
    return [
        {
            "input_ids": torch.tensor([[[padded_value, padded_value], [1.0, 2.0], [3.0, 4.0]]]),
            "attention_mask": torch.tensor([[0, 1, 1]]),
        },
        {
            "input_ids": torch.tensor([[[5.0, 6.0], [padded_value, padded_value], [padded_value, padded_value]]]),
            "attention_mask": torch.tensor([[1, 0, 0]]),
        },
    ]


def test_hooks_stream_masked_means_without_retaining_activations():
    hooks = _module("safety_kernel.discovery.hooks")
    model = HookModel()
    preexisting_calls = []
    preexisting = model.target.register_forward_hook(lambda *_: preexisting_calls.append("called"))
    try:
        result = hooks.collect_activation_statistics(model, {"target": model.target}, _batches())
        changed_padding = hooks.collect_activation_statistics(model, {"target": model.target}, _batches(-9000.0))
        count_after_collection = result["target"].count
        model(**_batches()[0])
    finally:
        preexisting.remove()

    assert set(result) == {"target"}
    assert result["target"].count == 2
    assert torch.equal(result["target"].mean, torch.tensor([3.5, 4.5, 8.0], dtype=torch.float64))
    assert torch.equal(result["target"].mean, changed_padding["target"].mean)
    assert not hasattr(result["target"], "activations")
    assert result["target"].count == count_after_collection
    assert len(preexisting_calls) == 5


def test_hooks_remove_themselves_when_forward_raises():
    hooks = _module("safety_kernel.discovery.hooks")
    model = HookModel(fail=True)
    preexisting_calls = []
    preexisting = model.target.register_forward_hook(lambda *_: preexisting_calls.append("called"))
    try:
        with pytest.raises(RuntimeError, match="synthetic"):
            hooks.collect_activation_statistics(model, {"target": model.target}, _batches()[:1])
        model.fail = False
        model(**_batches()[0])
    finally:
        preexisting.remove()
    assert len(preexisting_calls) == 2


def test_hooks_remove_partial_registrations_when_later_registration_raises(monkeypatch):
    hooks = _module("safety_kernel.discovery.hooks")
    first = nn.Linear(2, 3)
    second = nn.Linear(2, 3)
    preexisting_calls = []
    preexisting = first.register_forward_hook(lambda *_: preexisting_calls.append("called"))

    def raise_registration(_hook):
        raise RuntimeError("synthetic registration failure")

    monkeypatch.setattr(second, "register_forward_hook", raise_registration)

    try:
        with pytest.raises(RuntimeError, match="registration"):
            hooks.collect_activation_statistics(
                nn.Identity(),
                {"first": first, "second": second},
                [],
            )
        # A leaked collector hook would reject this rank-3 output without a current mask.
        first(torch.ones(1, 1, 2))
        assert preexisting_calls == ["called"]
    finally:
        preexisting.remove()


def test_hooks_move_tensor_batches_preserve_metadata_and_use_inference_mode(monkeypatch):
    hooks = _module("safety_kernel.discovery.hooks")

    class RecordingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(4, 2)
            self.target = nn.Linear(2, 3)
            self.seen = None

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, attention_mask, metadata):
            self.seen = (
                input_ids.device,
                attention_mask.device,
                metadata,
                torch.is_grad_enabled(),
                torch.is_inference_mode_enabled(),
            )
            return self.target(input_ids.float())

    model = RecordingModel()
    metadata = object()
    device_calls = []
    hook_modes = []
    monkeypatch.setattr(
        hooks,
        "get_model_input_device",
        lambda value: device_calls.append(value) or torch.device("cpu"),
        raising=False,
    )
    preexisting = model.target.register_forward_hook(
        lambda *_: hook_modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
    )
    try:
        hooks.collect_activation_statistics(
            model,
            {"target": model.target},
            [{"input_ids": torch.ones(2, 2), "attention_mask": torch.ones(2, 1), "metadata": metadata}],
        )
    finally:
        preexisting.remove()

    assert device_calls == [model]
    assert model.seen == (torch.device("cpu"), torch.device("cpu"), metadata, False, True)
    assert hook_modes == [(False, True)]


def test_hooks_accept_rank2_outputs_and_validate_width():
    hooks = _module("safety_kernel.discovery.hooks")
    model = HookModel()
    batch = {"input_ids": torch.tensor([[1.0, 2.0], [3.0, 4.0]]), "attention_mask": torch.ones(2, 1)}
    result = hooks.collect_activation_statistics(model, {"target": model.target}, [batch])
    assert result["target"].count == 2

    with pytest.raises(ValueError, match="width"):
        hooks.collect_activation_statistics(
            model,
            {"target": model.target},
            [batch],
            expected_widths={"target": 4},
        )


def test_hooks_reject_unsupported_output_rank_and_non_tensor_output():
    hooks = _module("safety_kernel.discovery.hooks")
    rank4_model = HookModel(rank4=True)
    with pytest.raises(ValueError, match="rank-2 or rank-3"):
        hooks.collect_activation_statistics(rank4_model, {"target": rank4_model.target}, _batches()[:1])

    class TupleLinear(nn.Linear):
        def forward(self, value):
            return (super().forward(value),)

    class TupleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.target = TupleLinear(2, 3)

        def get_input_embeddings(self):
            return self.target

        def forward(self, input_ids, attention_mask):
            return self.target(input_ids.float())

    tuple_model = TupleModel()
    preexisting_calls = []
    preexisting = tuple_model.target.register_forward_hook(lambda *_: preexisting_calls.append("called"))
    try:
        with pytest.raises(TypeError, match="tensor"):
            hooks.collect_activation_statistics(tuple_model, {"target": tuple_model.target}, _batches()[:1])
        # A leaked collector hook would raise the same TypeError on this direct call.
        tuple_model.target(torch.ones(1, 2))
    finally:
        preexisting.remove()
    assert preexisting_calls == ["called", "called"]
