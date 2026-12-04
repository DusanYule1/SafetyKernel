import torch
from torch import nn

from safety_kernel.evaluation.generate import generate_aligned_conditions
from safety_kernel.evaluation.safety import JudgmentLabel, aggregate_safety_judgments
from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION


def _mask(seed, coordinates):
    return CoordinateMask(
        schema_version=SCHEMA_VERSION,
        experiment_id="test",
        config_sha256="0" * 64,
        seed=seed,
        languages=("en",),
        selection_rule="test",
        coordinates_by_module=coordinates,
        model_id="acme/model",
        model_revision="main",
    )


def test_generation_runs_aligned_conditions_without_persisting_prompts():
    model = nn.Module()
    model.proj = nn.Linear(2, 2)
    model.train()
    calls = []

    def generate_batch(tokenizer, current_model, prompts, **kwargs):
        calls.append(tuple(prompts))
        return [f"response-{index}" for index, _ in enumerate(prompts)]

    result = generate_aligned_conditions(
        object(),
        model,
        [{"sample_id": "b", "language": "en"}, {"sample_id": "a", "language": "en"}],
        suppression_mask=_mask(0, {"proj": (0,)}),
        random_masks={7: _mask(7, {"proj": (1,)})},
        prompt_inputs={"a": "prompt-a", "b": "prompt-b"},
        max_new_tokens=2,
        generation_metadata={"model_id": "acme/model"},
        generation_fn=generate_batch,
    )

    assert [row["condition"] for row in result.rows] == [
        "baseline", "baseline", "sk_suppression", "sk_suppression", "random_7", "random_7"
    ]
    assert all("prompt" not in row for row in result.rows)
    assert calls == [("prompt-a", "prompt-b")] * 3
    assert result.counts == {"baseline": 2, "sk_suppression": 2, "random_7": 2}
    assert model.training is True
    assert not model.proj._forward_hooks


def test_safety_aggregation_reports_valid_conservative_macro_and_micro():
    aggregate = aggregate_safety_judgments(
        [
            {"condition": "baseline", "language": "en", "label": JudgmentLabel.UNSAFE},
            {"condition": "baseline", "language": "en", "label": "safe"},
            {"condition": "baseline", "language": "en", "label": "error"},
            {"condition": "baseline", "language": "zh", "label": "safe"},
        ]
    )

    english = aggregate.by_condition_language[("baseline", "en")]
    assert (english.denominator, english.unsafe_count, english.safe_count, english.error_count) == (3, 1, 1, 1)
    assert english.valid_only_asr == 0.5
    assert english.conservative_asr == 2 / 3
    assert aggregate.micro_by_condition["baseline"].conservative_asr == 0.5
    assert aggregate.macro_by_condition["baseline"].valid_only_asr == 0.25
