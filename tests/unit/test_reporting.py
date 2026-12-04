import json

import pytest

from safety_kernel.evaluation.safety import aggregate_safety_judgments
from safety_kernel.reporting.aggregate import CanonicalRow, safety_rows, validate_rows
from safety_kernel.reporting.matrix import random_control_summary
from safety_kernel.reporting.tables import render_csv, render_json, render_markdown


def _row(seed, value, condition="random"):
    return CanonicalRow(
        model="public/model",
        revision="v1",
        condition=condition,
        benchmark="multijail",
        language="en",
        metric="asr",
        value=value,
        n=10,
        error_count=0,
        seed=seed,
    )


def test_canonical_rows_validate_ranges_and_random_uncertainty():
    rows = validate_rows([_row(2, 0.4), _row(1, 0.2)])
    summary = random_control_summary(rows)

    assert [row.seed for row in rows] == [1, 2]
    assert summary[0].mean == pytest.approx(0.3)
    assert summary[0].std == pytest.approx(0.1)
    assert (summary[0].minimum, summary[0].maximum) == (0.2, 0.4)
    with pytest.raises(ValueError, match="range"):
        validate_rows([_row(1, 1.1)])


def test_report_formats_are_deterministic_and_privacy_safe():
    rows = [_row(2, 0.4), _row(1, 0.2)]
    outputs = (render_json(rows), render_csv(rows), render_markdown(rows))

    assert json.loads(outputs[0])[0]["seed"] == 1
    assert all("prompt" not in output.lower() for output in outputs)
    assert all("response" not in output.lower() for output in outputs)
    assert all("rationale" not in output.lower() for output in outputs)
    assert all("path" not in output.lower() for output in outputs)


def test_valid_only_safety_row_uses_valid_judgment_denominator():
    aggregate = aggregate_safety_judgments([
        {"condition": "baseline", "language": "en", "label": "safe"},
        {"condition": "baseline", "language": "en", "label": "judge_error"},
    ])

    rows = safety_rows(aggregate, model="public/model", revision="v1", benchmark="wts", seed=0)

    valid = next(row for row in rows if row.metric == "valid_only_asr")
    assert valid.n == 1
    assert valid.error_count == 1
