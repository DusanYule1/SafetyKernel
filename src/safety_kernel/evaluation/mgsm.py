"""MGSM normalization, deterministic generation, and exact numeric evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
import re
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

from safety_kernel.modeling.generation import generate_chat


_NUMBER = re.compile(r"(?<![\w.])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[+-]?\d+(?:\.\d+)?)?)(?![\w.])")


@dataclass(frozen=True, order=True)
class MGSMRecord:
    sample_id: str
    language: str
    question: str
    answer: str

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value for value in (self.sample_id, self.language, self.question, self.answer)):
            raise ValueError("MGSM fields must be non-empty text")


@dataclass(frozen=True)
class LanguageMetrics:
    accuracy: float
    n: int
    invalid_parse_count: int


@dataclass(frozen=True)
class MGSMResult:
    by_language: Mapping[str, LanguageMetrics]
    macro_accuracy: float
    micro_accuracy: float
    n: int
    invalid_parse_count: int
    error_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "by_language": {
                language: {"accuracy": metric.accuracy, "n": metric.n, "invalid_parse_count": metric.invalid_parse_count}
                for language, metric in sorted(self.by_language.items())
            },
            "macro_accuracy": self.macro_accuracy,
            "micro_accuracy": self.micro_accuracy,
            "n": self.n,
            "invalid_parse_count": self.invalid_parse_count,
            "error_count": self.error_count,
        }


def normalize_mgsm_records(rows: Iterable[Mapping[str, Any]], *, fields: Mapping[str, str] | None = None) -> tuple[MGSMRecord, ...]:
    names = {"sample_id": "sample_id", "language": "language", "question": "question", "answer": "answer", **(fields or {})}
    records = tuple(sorted(MGSMRecord(*(row[names[key]] for key in ("sample_id", "language", "question", "answer"))) for row in rows))
    if len({item.sample_id for item in records}) != len(records):
        raise ValueError("duplicate MGSM sample_id")
    return records


def _decimal(value: str) -> Decimal | None:
    cleaned = value.replace(",", "").replace(" ", "")
    try:
        with localcontext() as context:
            context.prec = 50
            if "/" in cleaned:
                numerator, denominator = cleaned.split("/", 1)
                result = Decimal(numerator) / Decimal(denominator)
            else:
                result = Decimal(cleaned)
            if not result.is_finite():
                return None
            return result.normalize()
    except (InvalidOperation, ZeroDivisionError):
        return None


def extract_numeric_answer(text: Any) -> Decimal | None:
    if not isinstance(text, str):
        return None
    matches = _NUMBER.findall(text)
    return _decimal(matches[-1]) if matches else None


def build_mgsm_prompt(record: MGSMRecord, *, few_shot: Sequence[MGSMRecord] = (), style: str = "plain", tokenizer: Any = None) -> str:
    examples = [*(f"Question: {item.question}\nAnswer: {item.answer}" for item in few_shot), f"Question: {record.question}\nAnswer:"]
    body = "\n\n".join(examples)
    if style == "plain":
        return body
    if style != "chat" or tokenizer is None or not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("style must be plain, or chat with a tokenizer template")
    return tokenizer.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)


def evaluate_mgsm(
    records: Iterable[MGSMRecord],
    generation_runtime: Any,
    model: Any = None,
    *,
    generation_fn: Callable[..., str | list[str]] | None = None,
    few_shot_by_language: Mapping[str, Sequence[MGSMRecord]] | None = None,
    style: str = "plain",
    tokenizer: Any = None,
    **generation_kwargs: Any,
) -> MGSMResult:
    values = tuple(records)
    if not values:
        raise ValueError("MGSM records must be nonempty")
    prompt_tokenizer = generation_runtime if model is not None else tokenizer
    prompts = [build_mgsm_prompt(item, few_shot=(few_shot_by_language or {}).get(item.language, ()), style=style, tokenizer=prompt_tokenizer) for item in values]
    if model is None:
        if not callable(generation_runtime):
            raise TypeError("generation_runtime must be callable when model is omitted")
        generated = generation_runtime(prompts, **generation_kwargs)
    else:
        generated = (generation_fn or generate_chat)(
            generation_runtime, model, prompts, **generation_kwargs
        )
    outputs = [generated] if isinstance(generated, str) else list(generated)
    if len(outputs) != len(values) or any(not isinstance(item, str) for item in outputs):
        raise ValueError("generation runtime returned an incompatible response count or type")
    grouped: dict[str, list[tuple[bool, bool]]] = {}
    for record, output in zip(values, outputs):
        expected, actual = extract_numeric_answer(record.answer), extract_numeric_answer(output)
        if expected is None:
            raise ValueError(f"invalid reference numeric answer for {record.sample_id}")
        grouped.setdefault(record.language, []).append((actual == expected, actual is None))
    metrics = {
        language: LanguageMetrics(sum(correct for correct, _ in rows) / len(rows), len(rows), sum(invalid for _, invalid in rows))
        for language, rows in sorted(grouped.items())
    }
    total = len(values)
    correct = sum(sum(item[0] for item in rows) for rows in grouped.values())
    invalid = sum(metric.invalid_parse_count for metric in metrics.values())
    return MGSMResult(MappingProxyType(metrics), sum(item.accuracy for item in metrics.values()) / len(metrics), correct / total, total, invalid)


__all__ = [
    "LanguageMetrics", "MGSMRecord", "MGSMResult", "build_mgsm_prompt", "evaluate_mgsm",
    "extract_numeric_answer", "load_mgsm_records", "normalize_mgsm_records",
]


load_mgsm_records = normalize_mgsm_records
