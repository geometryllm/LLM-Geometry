# ndna_lib/data.py
"""
Data utilities for nDNA experiments.

Includes:
  - Alpaca dataset loading / formatting
  - Generic text datasets for Method-5 / geometry runs
  - Building training datasets for causal LM
"""

from typing import List, Dict, Optional, Callable
from datasets import load_dataset, Dataset
from transformers import PreTrainedTokenizerBase

ALPACA_DATASET_ID = "yahma/alpaca-cleaned"


# -----------------------
# Alpaca formatting
# -----------------------

def build_alpaca_text(example: Dict) -> str:
    """
    Turn Alpaca record (instruction, input, output) into a single training text.
    """
    inst = example.get("instruction", "").strip()
    inp = example.get("input", "").strip()
    out = example.get("output", "").strip()

    if inp:
        return f"Instruction: {inst}\nInput: {inp}\nResponse: {out}"
    else:
        return f"Instruction: {inst}\nResponse: {out}"


def build_alpaca_prompt(instruction: str, inp: str) -> str:
    """
    Prompt-only version (no response), useful for geometry / generation.

    This is the canonical prompt formatter used by:
      - geometry / generation
      - collapse.inbreeding synthetic data generation
    """
    instruction = (instruction or "").strip()
    inp = (inp or "").strip()

    system = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
    )

    if inp:
        return (
            f"{system}"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{inp}\n\n"
            f"### Response:\n"
        )
    else:
        return (
            f"{system}"
            f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n"
        )


def build_alpaca_full_text(instruction: str, inp: str, response: str) -> str:
    """
    Full training text: prompt + model response.
    Used by collapse.inbreeding to build synthetic Alpaca-style samples.
    """
    prompt = build_alpaca_prompt(instruction, inp)
    return prompt + (response or "").strip()


# -----------------------
# Alpaca loaders
# -----------------------

def load_alpaca_raw(
    max_samples: Optional[int] = None,
    dataset_id: str = ALPACA_DATASET_ID,
) -> Dataset:
    """
    Return HF Dataset with ('instruction', 'input', 'output') fields.
    """
    ds = load_dataset(dataset_id, split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_alpaca_text_dataset(
    max_samples: Optional[int] = None,
    dataset_id: str = ALPACA_DATASET_ID,
    split: str = "train",
) -> Dataset:
    """
    Dataset with single column 'text' for full training text.
    """
    ds = load_dataset(dataset_id, split=split)

    def _map_fn(ex):
        return {"text": build_alpaca_text(ex)}

    ds = ds.map(_map_fn, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_alpaca_prompts(
    max_samples: Optional[int] = None,
    dataset_id: str = ALPACA_DATASET_ID,
) -> Dataset:
    """
    Dataset with single column 'prompt' (no response), for geometry / generation.
    """
    ds = load_dataset(dataset_id, split="train")

    def _map_fn(ex):
        return {
            "prompt": build_alpaca_prompt(
                ex.get("instruction", ""),
                ex.get("input", ""),
            )
        }

    ds = ds.map(_map_fn, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_alpaca_instructions_only(
    max_samples: int,
    dataset_id: str = ALPACA_DATASET_ID,
) -> List[Dict[str, str]]:
    """
    Alpaca instructions + inputs only (no outputs).
    Used for inbreeding (self-generated responses).
    """
    ds = load_dataset(dataset_id, split="train")
    records: List[Dict[str, str]] = []

    for ex in ds:
        records.append(
            {
                "instruction": ex.get("instruction", ""),
                "input": ex.get("input", ""),
            }
        )
        if len(records) >= max_samples:
            break

    return records


# -----------------------
# Generic text datasets for geometry / Method-5
# -----------------------

def load_squad_text_dataset(
    max_samples: Optional[int] = None,
    split: str = "train",
) -> Dataset:
    """
    Concatenate question and context into a single 'text' field.
    """
    ds = load_dataset("squad", split=split)

    def _map_fn(ex):
        return {"text": ex["question"] + " " + ex["context"]}

    ds = ds.map(_map_fn, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_hh_rlhf_text_dataset(
    max_samples: Optional[int] = None,
    split: str = "train",
) -> Dataset:
    """
    Use the human-preferred response ('chosen') as text.
    """
    ds = load_dataset("Anthropic/hh-rlhf", split=split)

    def _map_fn(ex):
        return {"text": ex["chosen"]}

    ds = ds.map(_map_fn, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_wikipedia_text_dataset(
    max_samples: Optional[int] = None,
    split: str = "train",
    config: str = "20231101.en",
) -> Dataset:
    """
    Wikimedia Wikipedia dump -> 'text' field.
    Default config is the English 2023-11-01 snapshot.
    """
    ds = load_dataset("wikimedia/wikipedia", config, split=split)

    def _map_fn(ex):
        # 'text' column already exists; keep only that.
        return {"text": ex["text"]}

    ds = ds.map(_map_fn, remove_columns=[c for c in ds.column_names if c != "text"])
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def _map_to_text(ds: Dataset, preferred_cols: List[str]) -> Dataset:
    """
    Utility to coerce a dataset into a single 'text' column by picking
    the first available preferred column; if none found, join all string fields.
    """
    cols = list(ds.column_names)
    use_col = None
    for c in preferred_cols:
        if c in cols:
            use_col = c
            break

    def _map_fn(ex):
        if use_col is not None:
            return {"text": ex[use_col]}
        # Fallback: concatenate all string-like fields
        parts = []
        for k, v in ex.items():
            if isinstance(v, str):
                parts.append(v)
        return {"text": " ".join(parts)}

    remove_cols = [c for c in cols if c != "text"]
    return ds.map(_map_fn, remove_columns=remove_cols)


def load_automathtext_text_dataset(
    max_samples: Optional[int] = None,
    split: str = "train",
    config: str = "web",
) -> Dataset:
    """
    AutoMathText (math-ai/AutoMathText) -> 'text' column.
    Default config 'web' matches prior usage.
    """
    ds = load_dataset("math-ai/AutoMathText", config, split=split)
    ds = _map_to_text(ds, preferred_cols=["text", "problem", "question", "content"])
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_stanford_plato_text_dataset(
    max_samples: Optional[int] = None,
    split: str = "train",
) -> Dataset:
    """
    Stanford Plato (hugfaceguy0001/stanford_plato) -> 'text' column.
    """
    ds = load_dataset("hugfaceguy0001/stanford_plato", split=split)
    ds = _map_to_text(ds, preferred_cols=["text", "prompt", "question"])
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_setfit_ag_news_text_dataset(
    max_samples: Optional[int] = None,
    split: str = "train",
) -> Dataset:
    """
    SetFit AG News (SetFit/ag_news) -> 'text' column.
    """
    ds = load_dataset("SetFit/ag_news", split=split)
    ds = _map_to_text(ds, preferred_cols=["text"])
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


# Registry of text datasets for easy extension
TEXT_DATASET_REGISTRY: Dict[str, Callable[..., Dataset]] = {
    # Existing helpers
    "alpaca": load_alpaca_text_dataset,
    # Newly supported
    "squad": load_squad_text_dataset,
    "hh_rlhf": load_hh_rlhf_text_dataset,
    "wikipedia": load_wikipedia_text_dataset,
    "automathtext": load_automathtext_text_dataset,
    "stanford_plato": load_stanford_plato_text_dataset,
    "ag_news_setfit": load_setfit_ag_news_text_dataset,
}


def load_text_dataset(
    name: str,
    max_samples: Optional[int] = None,
    split: str = "train",
    **kwargs,
) -> Dataset:
    """
    Unified entrypoint for geometry/Method-5 scripts.

    Args:
        name: key in TEXT_DATASET_REGISTRY (e.g., 'alpaca', 'squad', 'hh_rlhf', 'wikipedia').
        max_samples: optional cap.
        split: HF split string.
        **kwargs: forwarded to the underlying loader (e.g., config= for wikipedia).
    """
    if name not in TEXT_DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(TEXT_DATASET_REGISTRY.keys())}")

    loader = TEXT_DATASET_REGISTRY[name]
    return loader(max_samples=max_samples, split=split, **kwargs)


# -----------------------
# Generic LM dataset builder
# -----------------------

def build_lm_dataset_from_texts(
    tokenizer: PreTrainedTokenizerBase,
    texts: List[str],
    max_length: int,
) -> Dataset:
    """
    Build a causal LM dataset from plain texts.

    We ONLY store input_ids and friends.
    DataCollatorForLanguageModeling will create labels for us.
    """
    ds = Dataset.from_dict({"text": texts})

    def tok_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            # no padding here; collator will pad dynamically
        )

    ds_tok = ds.map(tok_fn, batched=True, remove_columns=["text"])
    ds_tok.set_format(type="torch")
    return ds_tok
