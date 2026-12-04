from __future__ import annotations

import json

import pytest
import torch

from safety_kernel.training.dataset import (
    CausalLMCollator,
    SFTFieldMapping,
    SFTRecord,
    grouped_split,
    load_sft_records,
    summarize_records,
    tokenize_sft_record,
    validate_language_coverage,
)


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize,
        add_generation_prompt=False,
        return_dict=False,
        return_assistant_tokens_mask=False,
    ):
        tokens = [1]
        assistant_mask = [0]
        for message in messages:
            marker = 2 if message["role"] == "user" else 3
            content = [10 + ord(char) % 20 for char in message["content"]]
            tokens.extend([marker, *content])
            assistant_mask.extend([0, *([1] * len(content))])
        if add_generation_prompt:
            tokens.append(3)
            assistant_mask.append(0)
        if not tokenize:
            return " ".join(map(str, tokens))
        if return_dict:
            return {"input_ids": tokens, "assistant_masks": assistant_mask}
        return tokens


class MaskFallbackTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        result = super().apply_chat_template(messages, **kwargs)
        if kwargs.get("tokenize") and not kwargs.get("return_dict") and len(messages) > 1:
            return [9, *result]
        return result


def _record(sample_id: str, source_id: str, language: str, response: str = "ok") -> SFTRecord:
    return SFTRecord(
        sample_id=sample_id,
        source_id=source_id,
        language=language,
        prompt="question",
        response=response,
    )


def test_load_records_uses_field_mapping_for_iterables_and_jsonl(tmp_path):
    rows = [
        {"id": "a", "group": "g", "lang": "en", "input": "q", "output": "r"},
        {"id": "b", "group": "h", "lang": "fr", "input": "q2", "output": "r2"},
    ]
    mapping = SFTFieldMapping(
        sample_id="id", source_id="group", language="lang", prompt="input", response="output"
    )
    expected = [
        SFTRecord("a", "g", "en", prompt="q", response="r"),
        SFTRecord("b", "h", "fr", prompt="q2", response="r2"),
    ]
    assert load_sft_records(rows, mapping) == expected

    path = tmp_path / "external.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    assert load_sft_records(path, mapping) == expected


def test_records_validate_ids_representations_and_language_coverage():
    with pytest.raises(ValueError, match="sample_id"):
        _record(" ", "g", "en")
    with pytest.raises(ValueError, match="exactly one"):
        SFTRecord("a", "g", "en", messages=({"role": "user", "content": "q"},), prompt="q", response="r")

    records = [_record(str(index), str(index), language) for index, language in enumerate(("en", "fr", "de", "es", "it", "zh"))]
    validate_language_coverage(records, ("en", "fr", "de", "es", "it", "zh"))
    with pytest.raises(ValueError, match="missing languages"):
        validate_language_coverage(records[:-1], ("en", "fr", "de", "es", "it", "zh"))


def test_grouped_split_is_deterministic_and_never_splits_sources():
    records = [
        _record("a-en", "a", "en"),
        _record("a-fr", "a", "fr"),
        _record("b-en", "b", "en"),
        _record("c-en", "c", "en"),
    ]
    first = grouped_split(records, validation_fraction=0.34, seed=7)
    second = grouped_split(list(reversed(records)), validation_fraction=0.34, seed=7)

    assert {record.sample_id for record in first.train} == {record.sample_id for record in second.train}
    assert {record.source_id for record in first.train}.isdisjoint(record.source_id for record in first.validation)
    assert set(first.train + first.validation) == set(records)
    assert summarize_records(records) == {"count": 4, "languages": {"en": 3, "fr": 1}, "sources": 3}
    assert "question" not in repr(summarize_records(records))


def test_tokenization_labels_only_assistant_response_and_falls_back_to_mask():
    record = _record("a", "g", "en", "yes")
    example = tokenize_sft_record(FakeTokenizer(), record, max_length=32)
    supervised = [token for token, label in zip(example["input_ids"], example["labels"]) if label != -100]
    assert supervised == [10 + ord(char) % 20 for char in "yes"]
    assert all(label == -100 for label in example["labels"][: -len("yes")])

    fallback = tokenize_sft_record(MaskFallbackTokenizer(), record, max_length=32)
    assert sum(label != -100 for label in fallback["labels"]) == len("yes")


def test_truncation_rejects_examples_without_supervised_tokens_and_collator_pads():
    with pytest.raises(ValueError, match="supervised"):
        tokenize_sft_record(FakeTokenizer(), _record("a", "g", "en", "answer"), max_length=3)

    collator = CausalLMCollator(pad_token_id=0)
    batch = collator(
        [
            {"input_ids": [1, 2], "attention_mask": [1, 1], "labels": [-100, 2]},
            {"input_ids": [3], "attention_mask": [1], "labels": [3]},
        ]
    )
    assert torch.equal(batch["input_ids"], torch.tensor([[1, 2], [3, 0]]))
    assert torch.equal(batch["attention_mask"], torch.tensor([[1, 1], [1, 0]]))
    assert torch.equal(batch["labels"], torch.tensor([[-100, 2], [3, -100]]))
