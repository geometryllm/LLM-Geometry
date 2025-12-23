# ndna_lib/training.py
"""
Generic causal LM fine-tuning utilities.

We fine-tune whatever model the LLMAdapter wraps, using HuggingFace Trainer.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers import (
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from .models import LLMAdapter, DEVICE


@dataclass
class TrainConfig:
    """
    Minimal training config.

    You can later extend this or load it from JSON.
    """
    output_dir: str
    max_steps: int = 200
    lr: float = 5e-5
    batch_size: int = 2
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    logging_steps: int = 50
    save_total_limit: int = 1


def finetune_causal_lm(
    adapter: LLMAdapter,
    train_dataset,
    cfg: TrainConfig,
) -> LLMAdapter:
    """
    Fine-tune the model in `adapter` on `train_dataset` with LM objective.

    Returns the SAME adapter object, with model weights updated.
    (We also save the model+tokenizer to cfg.output_dir.)
    """
    model = adapter.model
    tokenizer = adapter.tokenizer

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # AMP: use fp16/bf16 when on GPU, full fp32 on CPU
    use_fp16 = DEVICE == "cuda"
    use_bf16 = DEVICE == "cuda" and torch.cuda.is_bf16_supported()

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        overwrite_output_dir=True,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=cfg.lr,
        max_steps=cfg.max_steps,
        weight_decay=cfg.weight_decay,
        warmup_steps=int(cfg.warmup_frac * cfg.max_steps),
        logging_steps=cfg.logging_steps,
        save_steps=cfg.max_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=["none"],
        fp16=use_fp16 and not use_bf16,
        bf16=use_bf16,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    return adapter