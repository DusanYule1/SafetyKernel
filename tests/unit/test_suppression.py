import pytest
import torch
from torch import nn

from safety_kernel.intervention.suppression import suppress_activations
from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION


def _mask(coordinates):
    return CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="test",
        config_sha256="0" * 64,
        seed=0,
        languages=("en",),
        selection_rule="test",
        coordinates_by_module=coordinates,
        model_id="acme/model",
        model_revision="main",
    )


class TupleLinear(nn.Linear):
    def forward(self, value):
        output = super().forward(value)
        return output, output.sum(dim=-1)


def test_suppression_is_reversible_non_mutating_and_handles_tuple_output():
    model = nn.Module()
    model.proj = TupleLinear(2, 3, bias=False)
    model.proj.weight.data.fill_(1)
    value = torch.ones(1, 2)
    original, auxiliary = model.proj(value)

    with suppress_activations(model, _mask({"proj": (1,)})) as counts:
        suppressed, current_auxiliary = model.proj(value)
        assert counts.requested == counts.applied == 1
        assert torch.equal(suppressed, torch.tensor([[2.0, 0.0, 2.0]]))
        assert torch.equal(current_auxiliary, auxiliary)
        assert torch.equal(original, torch.full((1, 3), 2.0))

    restored, _ = model.proj(value)
    assert torch.equal(restored, original)
    assert not model.proj._forward_hooks


def test_suppression_prevalidates_all_coordinates_before_installing_hooks():
    model = nn.Module()
    model.proj = nn.Linear(2, 3)

    with pytest.raises(ValueError, match="out of range"):
        with suppress_activations(model, _mask({"proj": (3,)})):
            pass
    assert not model.proj._forward_hooks

    with pytest.raises(ValueError, match="missing module"):
        with suppress_activations(model, _mask({"missing": (0,)})):
            pass
