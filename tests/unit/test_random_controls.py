import random
from collections.abc import Sequence

import pytest
import torch
from torch import nn

from safety_kernel.intervention.masks import (
    canonical_coordinates,
    coordinates_by_module,
    mask_digest,
    validate_mask_for_model,
    validate_mask_widths,
)
from safety_kernel.intervention.random_controls import generate_random_controls
import safety_kernel.intervention.random_controls as random_controls_module
from safety_kernel.schemas import Coordinate, CoordinateMask, SCHEMA_VERSION


def _mask() -> CoordinateMask:
    return CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="synthetic-experiment",
        config_sha256="c" * 64,
        seed=3,
        languages=("en", "zh"),
        selection_rule="exact-intersection",
        coordinates_by_module={"a": (0, 2), "b": (1,)},
        model_id="example/tiny-model",
        model_revision="revision-1",
    )


def test_canonical_mask_helpers_sort_validate_and_delegate_model_compatibility() -> None:
    assert canonical_coordinates({"b": [2], "a": [3, 1]}) == (
        Coordinate("a", 1), Coordinate("a", 3), Coordinate("b", 2)
    )
    assert coordinates_by_module([Coordinate("b", 2), Coordinate("a", 3)]) == {
        "a": (3,), "b": (2,)
    }
    validate_mask_widths(_mask(), {"a": 4, "b": 3})

    model = nn.Module()
    model.a = nn.Linear(2, 4)
    model.b = nn.Linear(2, 3)
    validate_mask_for_model(_mask(), model)

    with pytest.raises(ValueError, match="out of range"):
        validate_mask_widths(_mask(), {"a": 2, "b": 3})


def test_random_controls_preserve_each_module_count_and_exclude_source() -> None:
    source = _mask()
    controls = generate_random_controls(source, {"a": 6, "b": 4}, seeds=[11, 12])

    assert len(controls) == 2
    for seed, control in zip((11, 12), controls):
        assert control.seed == seed
        assert {module: len(indices) for module, indices in control.coordinates_by_module.items()} == {"a": 2, "b": 1}
        assert not (set(control.coordinates_by_module["a"]) & {0, 2})
        assert not (set(control.coordinates_by_module["b"]) & {1})
        assert control.source_digests == {"source_mask": mask_digest(source)}
        assert control.selection_rule == "module_matched_random_without_replacement_excluding_source"


def test_random_controls_are_deterministic_and_do_not_touch_global_rngs() -> None:
    source = _mask()
    random.seed(81)
    torch.manual_seed(82)
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()

    first = generate_random_controls(source, {"a": 6, "b": 4}, seeds=[19])[0]
    second = generate_random_controls(source, {"a": 6, "b": 4}, seeds=[19])[0]

    assert first == second
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_random_controls_are_invariant_to_source_insertion_and_index_order() -> None:
    first_source = _mask()
    second_source = CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="synthetic-experiment",
        config_sha256="c" * 64,
        seed=3,
        languages=("en", "zh"),
        selection_rule="exact-intersection",
        coordinates_by_module={"b": (1,), "a": (2, 0)},
        model_id="example/tiny-model",
        model_revision="revision-1",
    )

    first = generate_random_controls(first_source, {"a": 20, "b": 10}, seeds=[37])[0]
    second = generate_random_controls(second_source, {"b": 10, "a": 20}, seeds=[37])[0]

    assert first == second
    assert mask_digest(first_source) == mask_digest(second_source)


def test_random_controls_do_not_materialize_large_candidate_ranges(monkeypatch) -> None:
    class NonMaterializedRange(Sequence):
        def __init__(self, stop: int) -> None:
            self.stop = stop

        def __len__(self) -> int:
            return self.stop

        def __getitem__(self, index):
            if isinstance(index, slice):
                return range(self.stop)[index]
            if index < 0:
                index += self.stop
            if index < 0 or index >= self.stop:
                raise IndexError
            return index

        def __iter__(self):
            raise AssertionError("large candidate range must not be iterated")

    monkeypatch.setattr(
        random_controls_module,
        "range",
        lambda stop: NonMaterializedRange(stop),
        raising=False,
    )

    control = generate_random_controls(_mask(), {"a": 100_000_000, "b": 4}, seeds=[41])[0]

    assert len(control.coordinates_by_module["a"]) == 2
    assert not set(control.coordinates_by_module["a"]) & {0, 2}


def test_random_control_omits_irrelevant_discovery_selection_metadata() -> None:
    values = _mask().to_dict()
    values["top_k"] = 3
    source = CoordinateMask.from_dict(values)

    control = generate_random_controls(source, {"a": 6, "b": 4}, seeds=[43])[0]

    assert control.top_k is None
    assert control.selection_sizes is None
    assert control.allow_selection_shortfall is None


def test_random_controls_reject_duplicate_seeds_and_insufficient_candidates() -> None:
    with pytest.raises(ValueError, match="unique"):
        generate_random_controls(_mask(), {"a": 6, "b": 4}, seeds=[1, 1])
    with pytest.raises(ValueError, match="insufficient.*a"):
        generate_random_controls(_mask(), {"a": 3, "b": 4}, seeds=[1])
