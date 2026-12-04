"""A lightweight, deterministic causal-LM SFT loop for masked LoRA."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
from pathlib import Path
import random
from typing import Any, Iterable, Mapping

import torch
from torch import nn
from torch.utils.data import DataLoader

from safety_kernel.schemas import CoordinateMask
from .dataset import (
    CausalLMCollator,
    SFTRecord,
    TokenizedSFTDataset,
    grouped_split,
    validate_language_coverage,
)
from .masked_lora import AdapterSummary, inject_masked_lora, save_adapter


@dataclass(frozen=True)
class SFTTrainingConfig:
    epochs: int = 1
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    max_length: int = 512
    validation_fraction: float = 0.1
    max_grad_norm: float | None = 1.0
    seed: int = 0
    output_dir: str | os.PathLike[str] = "training-output"
    required_languages: tuple[str, ...] | None = None
    save_epoch_checkpoints: bool = True

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "gradient_accumulation_steps", "max_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.learning_rate, (int, float)) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not isinstance(self.weight_decay, (int, float)) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        if not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive or None")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.required_languages is not None:
            object.__setattr__(self, "required_languages", tuple(self.required_languages))

    def artifact_config(self) -> dict[str, int | float]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "max_length": self.max_length,
            "validation_fraction": self.validation_fraction,
            **({"max_grad_norm": self.max_grad_norm} if self.max_grad_norm is not None else {}),
        }


@dataclass(frozen=True)
class TrainingSummary:
    train_examples: int
    validation_examples: int
    language_counts: Mapping[str, int]
    optimizer_steps: int
    train_losses: tuple[float, ...]
    validation_losses: tuple[float, ...]
    adapter: AdapterSummary


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model must contain parameters") from error


def _loss(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    outputs = model(**batch)
    loss = getattr(outputs, "loss", None)
    if loss is None and isinstance(outputs, Mapping):
        loss = outputs.get("loss")
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not torch.isfinite(loss):
        raise ValueError("causal LM must return a finite scalar response-only loss")
    return loss


def _validation_loss(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    previous = model.training
    model.eval()
    losses: list[float] = []
    try:
        with torch.no_grad():
            for batch in loader:
                moved = {key: value.to(device) for key, value in batch.items()}
                losses.append(float(_loss(model, moved).detach()))
    finally:
        model.train(previous)
    return sum(losses) / len(losses)


def train_masked_lora(
    model: nn.Module,
    tokenizer: Any,
    records: Iterable[SFTRecord],
    config: SFTTrainingConfig,
    mask: CoordinateMask,
    *,
    rank: int = 8,
    alpha: float = 16.0,
) -> TrainingSummary:
    """Train only masked adapter tensors and persist adapter-only checkpoints."""
    if not isinstance(config, SFTTrainingConfig):
        raise TypeError("config must be SFTTrainingConfig")
    records = tuple(records)
    if not records or any(not isinstance(record, SFTRecord) for record in records):
        raise ValueError("records must contain SFTRecord values")
    if len({record.sample_id for record in records}) != len(records):
        raise ValueError("sample_id values must be unique")
    if config.required_languages is not None:
        validate_language_coverage(records, config.required_languages)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError("tokenizer must define a nonnegative pad_token_id")

    _seed_everything(config.seed)
    split = grouped_split(records, validation_fraction=config.validation_fraction, seed=config.seed)
    if not split.train:
        raise ValueError("grouped split produced no training examples")
    train_dataset = TokenizedSFTDataset(tokenizer, split.train, max_length=config.max_length)
    validation_dataset = (
        TokenizedSFTDataset(tokenizer, split.validation, max_length=config.max_length)
        if split.validation
        else None
    )
    collator = CausalLMCollator(pad_token_id)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )
    validation_loader = (
        DataLoader(validation_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
        if validation_dataset is not None
        else None
    )

    adapter = inject_masked_lora(model, mask, rank=rank, alpha=alpha)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("adapter injection produced no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    device = _model_device(model)
    original_mode = model.training
    optimizer_steps = 0
    train_losses: list[float] = []
    validation_losses: list[float] = []
    output_dir = Path(config.output_dir)
    try:
        model.train()
        for epoch in range(config.epochs):
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0
            epoch_losses: list[float] = []
            batch_count = len(train_loader)
            for batch_index, batch in enumerate(train_loader, 1):
                moved = {key: value.to(device) for key, value in batch.items()}
                loss = _loss(model, moved)
                epoch_losses.append(float(loss.detach()))
                loss.backward()
                accumulated += 1
                should_step = (
                    accumulated == config.gradient_accumulation_steps or batch_index == batch_count
                )
                if should_step:
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad.div_(accumulated)
                    if config.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1
                    accumulated = 0
            train_losses.append(sum(epoch_losses) / len(epoch_losses))
            if validation_loader is not None:
                validation_losses.append(_validation_loss(model, validation_loader, device))
            if config.save_epoch_checkpoints:
                save_adapter(
                    model,
                    output_dir / f"checkpoint-epoch-{epoch + 1}",
                    mask,
                    config=config.artifact_config(),
                )
        save_adapter(model, output_dir / "final", mask, config=config.artifact_config())
    finally:
        model.train(original_mode)

    language_counts = dict(sorted(Counter(record.language for record in records).items()))
    return TrainingSummary(
        train_examples=len(split.train),
        validation_examples=len(split.validation),
        language_counts=language_counts,
        optimizer_steps=optimizer_steps,
        train_losses=tuple(train_losses),
        validation_losses=tuple(validation_losses),
        adapter=adapter,
    )


__all__ = ["SFTTrainingConfig", "TrainingSummary", "train_masked_lora"]
