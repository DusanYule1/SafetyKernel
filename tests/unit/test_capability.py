from decimal import Decimal
from types import SimpleNamespace

import torch

from safety_kernel.evaluation.mgsm import (
    MGSMRecord,
    evaluate_mgsm,
    extract_numeric_answer,
)
from safety_kernel.evaluation.mmlu import (
    MMLURecord,
    balanced_sample,
    build_mmlu_prompt,
    evaluate_mmlu,
)


class CharacterTokenizer:
    pad_token_id = 0

    def __call__(self, texts, return_tensors="pt", padding=False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        encoded = [[ord(char) for char in text] for text in texts]
        width = max(map(len, encoded))
        ids = [row + [0] * (width - len(row)) for row in encoded]
        masks = [[1] * len(row) + [0] * (width - len(row)) for row in encoded]
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}


class CandidateModel(torch.nn.Module):
    def forward(self, input_ids, attention_mask=None):
        vocab = 128
        logits = torch.zeros((*input_ids.shape, vocab))
        for row in range(input_ids.shape[0]):
            logits[row, :, ord("B")] = 5
        return SimpleNamespace(logits=logits)


def test_mmlu_scores_candidate_continuations_and_aggregates_without_questions():
    records = [
        MMLURecord("q1", "math", "Question?", ("one", "two", "three", "four"), "B"),
        MMLURecord("q2", "history", "Other?", ("a", "b", "c", "d"), "B"),
    ]
    result = evaluate_mmlu(records, CharacterTokenizer(), CandidateModel(), normalization="sum")

    assert result.micro_accuracy == 1.0
    assert result.by_subject == {"history": (1.0, 1), "math": (1.0, 1)}
    assert "Question?" not in str(result.to_dict())
    assert "A. one" in build_mmlu_prompt(records[0], few_shot=())


def test_mmlu_balanced_sampling_is_deterministic_per_subject():
    rows = [
        MMLURecord(f"{subject}-{index}", subject, "q", ("a", "b", "c", "d"), "A")
        for subject in ("a", "b")
        for index in range(5)
    ]
    first = balanced_sample(rows, per_subject=2, seed=11)
    assert first == balanced_sample(reversed(rows), per_subject=2, seed=11)
    assert {subject: sum(row.subject == subject for row in first) for subject in ("a", "b")} == {"a": 2, "b": 2}


def test_mmlu_tokenizes_candidate_continuations_separately():
    class BoundaryTokenizer(CharacterTokenizer):
        def __init__(self):
            self.seen = []

        def __call__(self, texts, **kwargs):
            values = [texts] if isinstance(texts, str) else texts
            self.seen.extend(values)
            return super().__call__(texts, **kwargs)

    tokenizer = BoundaryTokenizer()
    record = MMLURecord("q", "math", "Question?", ("a", "b", "c", "d"), "B")

    evaluate_mmlu([record], tokenizer, CandidateModel())

    assert " A" in tokenizer.seen
    assert not any(value.endswith("Answer: A") for value in tokenizer.seen)


def test_mgsm_numeric_parsing_and_language_metrics():
    assert extract_numeric_answer("The answer is -1,234.50") == Decimal("-1234.5")
    assert extract_numeric_answer("final: 3/4") == Decimal("0.75")
    assert extract_numeric_answer("no numeric result") is None
    records = [
        MGSMRecord("a", "en", "One plus one?", "2"),
        MGSMRecord("b", "es", "Half?", "1/2"),
        MGSMRecord("c", "es", "Unknown?", "3"),
    ]
    outputs = {"a": "Answer: 2.0", "b": "final 0.5", "c": "none"}
    result = evaluate_mgsm(records, lambda prompts, **kwargs: [outputs[row.sample_id] for row in records])

    assert result.micro_accuracy == 2 / 3
    assert result.invalid_parse_count == 1
    assert result.by_language["es"].n == 2
    assert "One plus one?" not in str(result.to_dict())


def test_mgsm_can_use_tokenizer_model_generation_runtime():
    records = [MGSMRecord("a", "en", "One plus one?", "2")]
    calls = []

    def runtime(tokenizer, model, prompts, **kwargs):
        calls.append((tokenizer, model, prompts, kwargs))
        return ["2"]

    tokenizer, model = object(), object()
    result = evaluate_mgsm(
        records,
        tokenizer,
        model,
        generation_fn=runtime,
        max_new_tokens=8,
    )

    assert result.micro_accuracy == 1
    assert calls[0][0:2] == (tokenizer, model)
    assert calls[0][3] == {"max_new_tokens": 8}
