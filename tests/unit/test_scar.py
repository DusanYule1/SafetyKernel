import math
import inspect

import pytest
import torch

from safety_kernel.discovery.scar import compute_scar, select_top_k


def _aggregate(count: int, means: list[float], population_stds: list[float]):
    return {
        "count": count,
        "mean": means,
        "m2": [(std**2) * count for std in population_stds],
    }


def test_scar_uses_legacy_pooling_and_additive_module_zscores() -> None:
    eps = 1e-6
    unsafe = {"layer": _aggregate(3, [3.0, 1.0], [2.0, 2.0])}
    safe = {"layer": _aggregate(4, [1.0, 2.0], [1.0, 1.0])}

    rows = compute_scar(unsafe, safe, eps=eps)

    pooled = math.sqrt(((3 - 1) * 2.0**2 + (4 - 1) * 1.0**2) / (3 + 4 - 2) + eps)
    expected_es = torch.tensor([2.0 / (pooled + eps), -1.0 / (pooled + eps)], dtype=torch.float64)
    expected_z_es = (expected_es - expected_es.mean()) / (expected_es.std(correction=0) + eps)
    assert rows[0].pooled_std == pytest.approx(pooled)
    assert rows[0].es == pytest.approx(expected_es[0].item())
    assert rows[0].sas_z == pytest.approx(1.0, abs=2e-6)
    assert rows[0].z_es == pytest.approx(expected_z_es[0].item())
    assert rows[0].scar_score == pytest.approx(rows[0].sas_z + rows[0].z_es)
    assert rows[0].eligible is True
    assert rows[1].eligible is False
    assert all(math.isfinite(value) for row in rows for value in row.numeric_values())


def test_scar_constant_module_is_finite_with_zero_zscores() -> None:
    rows = compute_scar(
        {"constant": _aggregate(2, [2.0, 2.0], [0.0, 0.0])},
        {"constant": _aggregate(2, [1.0, 1.0], [0.0, 0.0])},
        eps=1e-8,
    )

    assert [(row.sas_z, row.z_es, row.scar_score) for row in rows] == [(0.0, 0.0, 0.0)] * 2
    assert all(math.isfinite(value) for row in rows for value in row.numeric_values())


def test_scar_has_no_eligibility_bypass() -> None:
    assert "positive_delta_only" not in inspect.signature(compute_scar).parameters


def test_scar_rejects_zero_width_module_aggregates() -> None:
    with pytest.raises(ValueError, match="positive width"):
        compute_scar(
            {"empty": _aggregate(2, [], [])},
            {"empty": _aggregate(2, [], [])},
        )


@pytest.mark.parametrize("module", [1, "", None])
def test_scar_rejects_invalid_module_mapping_keys(module) -> None:
    aggregate = _aggregate(2, [1.0], [0.0])

    with pytest.raises(ValueError, match="module names must be nonempty strings"):
        compute_scar({module: aggregate}, {module: aggregate})


def test_scar_accepts_typed_moments_and_emits_complete_rows() -> None:
    from safety_kernel.discovery.statistics import StreamingMoments

    unsafe = StreamingMoments()
    unsafe.update(torch.tensor([[2.0, 4.0], [4.0, 6.0]]))
    safe = StreamingMoments()
    safe.update(torch.tensor([[1.0, 5.0], [3.0, 7.0]]))

    rows = compute_scar({"m": unsafe}, {"m": safe})

    assert set(rows[0].to_dict()) == {
        "module", "index", "mean_unsafe", "mean_safe", "std_unsafe", "std_safe",
        "n_unsafe", "n_safe", "delta", "pooled_std", "es", "z_es", "sas_z",
        "scar_score", "eligible", "global_rank", "eligible_rank", "selected",
    }
    assert [row.eligible for row in rows] == [True, False]


@pytest.mark.parametrize(
    "unsafe,safe,match",
    [
        ({"a": _aggregate(2, [1.0], [0.0])}, {"b": _aggregate(2, [0.0], [0.0])}, "modules"),
        ({"a": _aggregate(2, [1.0], [0.0])}, {"a": _aggregate(2, [0.0, 1.0], [0.0, 0.0])}, "width"),
        ({"a": _aggregate(1, [1.0], [0.0])}, {"a": _aggregate(2, [0.0], [0.0])}, "at least 2"),
        ({"a": {"count": 2, "mean": [float("nan")], "m2": [0.0]}}, {"a": _aggregate(2, [0.0], [0.0])}, "finite"),
    ],
)
def test_scar_rejects_incompatible_or_invalid_aggregates(unsafe, safe, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        compute_scar(unsafe, safe)


def test_global_ranking_uses_module_and_index_for_ties() -> None:
    unsafe = {
        "z": _aggregate(2, [1.0, 1.0], [1.0, 1.0]),
        "a": _aggregate(2, [1.0, 1.0], [1.0, 1.0]),
    }
    safe = {
        "z": _aggregate(2, [0.0, 0.0], [1.0, 1.0]),
        "a": _aggregate(2, [0.0, 0.0], [1.0, 1.0]),
    }

    selected = select_top_k(compute_scar(unsafe, safe), top_k=3)

    assert [(row.module, row.index, row.global_rank) for row in selected] == [
        ("a", 0, 1), ("a", 1, 2), ("z", 0, 3)
    ]
    assert [row.eligible_rank for row in selected] == [1, 2, 3]
    assert all(row.selected for row in selected)


def test_selection_requires_positive_top_k_and_explicit_shortfall() -> None:
    rows = compute_scar(
        {"m": _aggregate(2, [1.0, 0.0], [1.0, 1.0])},
        {"m": _aggregate(2, [0.0, 1.0], [1.0, 1.0])},
    )

    with pytest.raises(ValueError, match="positive integer"):
        select_top_k(rows, top_k=0)
    with pytest.raises(ValueError, match="eligible"):
        select_top_k(rows, top_k=2)
    assert len(select_top_k(rows, top_k=2, allow_shortfall=True)) == 1
