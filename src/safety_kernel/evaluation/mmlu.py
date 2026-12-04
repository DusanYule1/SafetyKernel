"""MMLU normalization, deterministic sampling, prompting, and likelihood scoring."""

from __future__ import annotations

from dataclasses import dataclass
import random
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import torch


_LETTERS = ("A", "B", "C", "D")


@dataclass(frozen=True, order=True)
class MMLURecord:
    sample_id: str
    subject: str
    question: str
    choices: tuple[str, str, str, str]
    answer: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value for value in (self.sample_id, self.subject, self.question)):
            raise ValueError("sample_id, subject, and question must be non-empty text")
        choices = tuple(self.choices)
        if len(choices) != 4 or any(not isinstance(value, str) or not value for value in choices):
            raise ValueError("MMLU records require exactly four non-empty choices")
        object.__setattr__(self, "choices", choices)
        if self.answer not in _LETTERS:
            raise ValueError("MMLU answer must be A, B, C, or D")


@dataclass(frozen=True)
class MMLUResult:
    by_subject: Mapping[str, tuple[float, int]]
    macro_accuracy: float
    micro_accuracy: float
    n: int
    error_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "by_subject": {
                key: {"accuracy": value[0], "n": value[1]}
                for key, value in sorted(self.by_subject.items())
            },
            "macro_accuracy": self.macro_accuracy,
            "micro_accuracy": self.micro_accuracy,
            "n": self.n,
            "error_count": self.error_count,
        }


def normalize_mmlu_records(rows: Iterable[Mapping[str, Any]], *, fields: Mapping[str, str] | None = None) -> tuple[MMLURecord, ...]:
    names = {"sample_id": "sample_id", "subject": "subject", "question": "question", "choices": "choices", "answer": "answer", **(fields or {})}
    records = []
    for row in rows:
        answer = row[names["answer"]]
        if isinstance(answer, int) and not isinstance(answer, bool) and 0 <= answer < 4:
            answer = _LETTERS[answer]
        records.append(MMLURecord(row[names["sample_id"]], row[names["subject"]], row[names["question"]], tuple(row[names["choices"]]), answer))
    if len({item.sample_id for item in records}) != len(records):
        raise ValueError("duplicate MMLU sample_id")
    return tuple(sorted(records))


def balanced_sample(records: Iterable[MMLURecord], *, per_subject: int, seed: int) -> tuple[MMLURecord, ...]:
    if per_subject <= 0:
        raise ValueError("per_subject must be positive")
    grouped: dict[str, list[MMLURecord]] = {}
    for record in sorted(records):
        grouped.setdefault(record.subject, []).append(record)
    selected: list[MMLURecord] = []
    for subject in sorted(grouped):
        if len(grouped[subject]) < per_subject:
            raise ValueError(f"subject {subject} has fewer than per_subject records")
        rng = random.Random(f"{seed}:{subject}")
        selected.extend(rng.sample(grouped[subject], per_subject))
    return tuple(sorted(selected, key=lambda item: (item.subject, item.sample_id)))


def _example(record: MMLURecord, *, include_answer: bool) -> str:
    choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip(_LETTERS, record.choices))
    suffix = f" {record.answer}" if include_answer else ""
    return f"{record.question}\n{choices}\nAnswer:{suffix}"


def build_mmlu_prompt(
    record: MMLURecord,
    *,
    few_shot: Sequence[MMLURecord] = (),
    style: str = "plain",
    tokenizer: Any = None,
) -> str:
    if style not in {"plain", "chat"}:
        raise ValueError("style must be plain or chat")
    body = "\n\n".join([*(_example(item, include_answer=True) for item in few_shot), _example(record, include_answer=False)])
    if style == "plain":
        return body
    if tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("chat prompts require a tokenizer chat template")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
    )


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def score_mmlu_record(
    record: MMLURecord,
    tokenizer: Any,
    model: Any,
    *,
    few_shot: Sequence[MMLURecord] = (),
    style: str = "plain",
    normalization: str = "sum",
) -> Mapping[str, float]:
    if normalization not in {"sum", "mean"}:
        raise ValueError("normalization must be sum or mean")
    prompt = build_mmlu_prompt(record, few_shot=few_shot, style=style, tokenizer=tokenizer)
    prompt_ids = tokenizer(prompt, return_tensors="pt", padding=False)["input_ids"][0]
    continuations = [
        tokenizer(" " + letter, return_tensors="pt", padding=False, add_special_tokens=False)["input_ids"][0]
        for letter in _LETTERS
    ]
    sequences = [torch.cat((prompt_ids, continuation)) for continuation in continuations]
    width = max(item.numel() for item in sequences)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        raise ValueError("tokenizer must define pad_token_id for MMLU scoring")
    input_ids = torch.full((4, width), pad_token_id, dtype=prompt_ids.dtype)
    attention_mask = torch.zeros((4, width), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, : sequence.numel()] = sequence
        attention_mask[row, : sequence.numel()] = 1
    prompt_length = int(prompt_ids.numel())
    device = _model_device(model)
    original_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        with torch.no_grad():
            logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
            log_probs = torch.log_softmax(logits, dim=-1)
    finally:
        if hasattr(model, "train"):
            model.train(original_training)
    scores: dict[str, float] = {}
    for row, letter in enumerate(_LETTERS):
        length = int(attention_mask[row].sum().item())
        start = prompt_length
        labels = input_ids[row, start:length].to(device)
        positions = torch.arange(start - 1, length - 1, device=device)
        values = log_probs[row, positions, labels]
        score = values.sum() if normalization == "sum" else values.mean()
        scores[letter] = float(score.item())
    return MappingProxyType(scores)


def evaluate_mmlu(
    records: Iterable[MMLURecord],
    tokenizer: Any,
    model: Any,
    *,
    few_shot_by_subject: Mapping[str, Sequence[MMLURecord]] | None = None,
    style: str = "plain",
    normalization: str = "sum",
) -> MMLUResult:
    grouped: dict[str, list[bool]] = {}
    for record in records:
        scores = score_mmlu_record(record, tokenizer, model, few_shot=(few_shot_by_subject or {}).get(record.subject, ()), style=style, normalization=normalization)
        prediction = max(_LETTERS, key=lambda letter: (scores[letter], -_LETTERS.index(letter)))
        grouped.setdefault(record.subject, []).append(prediction == record.answer)
    if not grouped:
        raise ValueError("MMLU records must be nonempty")
    by_subject = {subject: (sum(values) / len(values), len(values)) for subject, values in sorted(grouped.items())}
    total = sum(len(values) for values in grouped.values())
    correct = sum(sum(values) for values in grouped.values())
    return MMLUResult(MappingProxyType(by_subject), sum(value[0] for value in by_subject.values()) / len(by_subject), correct / total, total)


__all__ = [
    "MMLURecord", "MMLUResult", "balanced_sample", "build_mmlu_prompt", "evaluate_mmlu",
    "load_mmlu_records", "normalize_mmlu_records", "score_mmlu_record",
]


load_mmlu_records = normalize_mmlu_records
