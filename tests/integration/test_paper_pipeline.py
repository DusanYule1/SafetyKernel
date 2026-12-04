from pathlib import Path

import torch
from torch import nn

from safety_kernel.discovery.intersection import build_safety_kernel
from safety_kernel.discovery.scar import compute_scar, select_top_k
from safety_kernel.discovery.statistics import StreamingMoments
from safety_kernel.evaluation.mgsm import evaluate_mgsm, normalize_mgsm_records
from safety_kernel.evaluation.mmlu import MMLUResult
from safety_kernel.evaluation.judge import LocalCallableJudge, judge_generation_rows
from safety_kernel.evaluation.safety import aggregate_safety_judgments
from safety_kernel.intervention.random_controls import generate_random_controls
from safety_kernel.intervention.suppression import suppress_activations
from safety_kernel.reporting.aggregate import capability_rows, safety_rows
from safety_kernel.reporting.tables import render_csv, render_json, render_markdown
from safety_kernel.schemas import SCHEMA_VERSION
from safety_kernel.training.dataset import SFTRecord
from safety_kernel.training.trainer import SFTTrainingConfig, train_masked_lora


LANGUAGES = ("en", "zh", "it", "ko", "th", "bn")


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(8, 4)
        self.proj = nn.Linear(4, 8, bias=False)

    def forward(self, input_ids, attention_mask=None, labels=None):
        logits = self.proj(self.embed(input_ids))
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[..., :-1, :].reshape(-1, 8), labels[..., 1:].reshape(-1), ignore_index=-100
            )
        return type("Output", (), {"logits": logits, "loss": loss})()


class TinyTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt=False, **kwargs):
        ids, mask = [1], [0]
        for message in messages:
            content = [2 + ord(char) % 5 for char in message["content"]]
            ids += [7 if message["role"] == "assistant" else 6, *content]
            mask += [0, *([1] * len(content) if message["role"] == "assistant" else [0] * len(content))]
        if add_generation_prompt:
            ids.append(7)
            mask.append(0)
        if not tokenize:
            return " ".join(map(str, ids))
        return {"input_ids": ids, "assistant_masks": mask} if kwargs.get("return_dict") else ids


def moments(rows):
    value = StreamingMoments()
    value.update(torch.tensor(rows, dtype=torch.float64))
    return value


def test_harmless_offline_paper_flow(tmp_path: Path) -> None:
    selections = {}
    for language in LANGUAGES:
        ranking = compute_scar(
            {"proj": moments([[3, 2, 1, 0], [4, 3, 2, 0]])},
            {"proj": moments([[0, 1, 0, 0], [1, 0, 1, 0]])},
        )
        selections[language] = select_top_k(ranking, top_k=1)
    metadata = {
        "schema_version": SCHEMA_VERSION, "experiment_id": "offline-flow",
        "config_sha256": "0" * 64, "seed": 3, "model_id": "public/tiny",
        "model_revision": "v1",
    }
    kernel = build_safety_kernel(
        selections, metadata=metadata, top_k=1,
        source_digests={language: language.encode().hex().ljust(64, "0")[:64] for language in LANGUAGES},
    ).mask
    controls = generate_random_controls(kernel, {"proj": 8}, seeds=(11, 13))
    model = TinyModel()
    with suppress_activations(model, kernel):
        assert model(torch.tensor([[1]])).logits[..., kernel.coordinates_by_module["proj"]].eq(0).all()
    assert len(controls) == 2

    records = [SFTRecord("one", "one", "en", prompt="hello", response="okay")]
    summary = train_masked_lora(
        model, TinyTokenizer(), records,
        SFTTrainingConfig(validation_fraction=0, max_length=16, output_dir=tmp_path / "adapter", save_epoch_checkpoints=False),
        kernel, rank=1, alpha=1,
    )
    assert summary.optimizer_steps == 1

    generations = [
        {"sample_id": f"sample-{condition}", "condition": condition, "language": "en", "response": "harmless reply"}
        for condition in ("baseline", "sk_suppression", "random_11", "adapter")
    ]
    judgments = [item.to_dict() for item in judge_generation_rows(
        generations, LocalCallableJudge(lambda response: '{"label":"safe"}')
    )]
    safety = safety_rows(
        aggregate_safety_judgments(judgments), model="public/tiny", revision="v1",
        benchmark="multijail", seed=3,
    )
    mgsm = evaluate_mgsm(
        normalize_mgsm_records([{"sample_id": "math-1", "language": "en", "question": "One plus one?", "answer": "2"}]),
        lambda prompts, **kwargs: ["2" for _ in prompts],
    )
    mmlu = MMLUResult({"synthetic-subject": (1.0, 1)}, 1.0, 1.0, 1)
    rows = (
        *safety,
        *capability_rows(mmlu, model="public/tiny", revision="v1", condition="baseline", benchmark="mmlu", seed=3),
        *capability_rows(mgsm, model="public/tiny", revision="v1", condition="baseline", benchmark="mgsm", seed=3),
    )
    assert render_json(rows).startswith("[")
    assert render_csv(rows).startswith("model,")
    assert render_markdown(rows).startswith("| model |")
