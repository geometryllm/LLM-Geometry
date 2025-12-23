"""
scripts/run_method5_generic.py

Run Method 5 metrics (E_l, FR geometry, belief norms, dataset-averaged kappa, nDNA_pred)
for configurable models and datasets.

Key correctness points:
- Curvature κ is computed as an expectation over supervised (x,t) positions via
  geo.spectral_curvature_for_loader (teacher-forced labels != -100).
- Dataset shuffle handling:
    * non-streaming Dataset.shuffle(seed=...)  (NO buffer_size)
    * streaming IterableDataset.shuffle(seed=..., buffer_size=...)
  (HF docs show this split.)
"""

from __future__ import annotations

import os
import json
import argparse
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from datasets import load_dataset, Dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

import ndna_lib.geometry as geo


# -----------------------------
# Dataset text extractors
# -----------------------------

def _plato_example_to_text(ex: Dict[str, Any]) -> str:
    parts: List[str] = []

    title = ex.get("title")
    if title:
        parts.append(str(title))

    preamble = ex.get("preamble")
    if isinstance(preamble, list):
        for para in preamble:
            if para:
                parts.append(str(para))

    main_text = ex.get("main_text")
    if isinstance(main_text, list):
        for section in main_text:
            if not isinstance(section, dict):
                continue

            main_content = section.get("main_content")
            if isinstance(main_content, list):
                for content in main_content:
                    if content:
                        parts.append(str(content))

            subsections = section.get("subsections")
            if isinstance(subsections, list):
                for subsec in subsections:
                    if not isinstance(subsec, dict):
                        continue
                    subsec_content = subsec.get("content")
                    if isinstance(subsec_content, list):
                        for content in subsec_content:
                            if content:
                                parts.append(str(content))

    return " ".join(parts).strip()


def _load_and_materialize_texts(
    *,
    dataset_key: str,
    split: str,
    streaming: bool,
    shuffle: bool,
    seed: int,
    max_samples: int,
    ag_label: Optional[int],
    automath_config: str,
    shuffle_buffer_size: int,
) -> Dataset:
    """
    Returns an in-memory HF Dataset with a single column: 'text'.

    Why we materialize:
    - Method 5 runs multiple passes (E, FR, kappa, belief norms).
    - Streaming datasets are one-pass iterators; without materialization you will exhaust them.
    - For Method 5 you almost always want an explicit max_samples anyway.
    """
    if max_samples <= 0:
        raise ValueError("--max-samples must be > 0")

    # Default streaming behavior per dataset
    # AutoMathText is huge: strongly prefer streaming for reliability.
    if dataset_key in ["automathtext_web", "automathtext"] and not streaming:
        print("[warn] AutoMathText non-streaming load can fail and/or download huge data; forcing streaming=True.")
        streaming = True

    # Load raw dataset
    if dataset_key == "ag_news_setfit":
        ds = load_dataset("SetFit/ag_news", split=split, streaming=streaming)
        def ex_to_text(ex):
            if ag_label is not None and ex.get("label", None) != ag_label:
                return None
            t = ex.get("text", None)
            return None if t is None else str(t).strip()

    elif dataset_key == "ag_news_business":
        # Original AG News dataset, label==2 is Business
        ds = load_dataset("ag_news", split=split, streaming=streaming)
        def ex_to_text(ex):
            if ex.get("label", None) != 2:
                return None
            t = ex.get("text", None)
            return None if t is None else str(t).strip()

    elif dataset_key == "stanford_plato":
        ds = load_dataset("hugfaceguy0001/stanford_plato", split=split, streaming=streaming)
        def ex_to_text(ex):
            t = _plato_example_to_text(ex)
            return t if t else None

    elif dataset_key in ["automathtext_web", "automathtext"]:
        # Your intended subset is web-0.50-to-1.00
        ds = load_dataset("math-ai/AutoMathText", automath_config, split=split, streaming=streaming)
        def ex_to_text(ex):
            t = ex.get("text", None)
            return None if t is None else str(t).strip()

    else:
        raise ValueError(
            f"Unknown --dataset {dataset_key!r}. "
            "Supported: ag_news_setfit, ag_news_business, stanford_plato, automathtext_web."
        )

    # Shuffle: IMPORTANT: buffer_size only for streaming/IterableDataset
    if shuffle:
        if streaming:
            ds = ds.shuffle(seed=seed, buffer_size=int(shuffle_buffer_size))
        else:
            ds = ds.shuffle(seed=seed)

    # Materialize texts
    texts: List[str] = []
    for ex in ds:
        t = ex_to_text(ex)
        if not t:
            continue
        texts.append(t)
        if len(texts) >= max_samples:
            break

    if len(texts) == 0:
        raise RuntimeError(f"No usable texts produced for dataset={dataset_key} (after filtering).")

    return Dataset.from_dict({"text": texts})


def _safe_model_tag(model_name: str) -> str:
    return model_name.replace("/", "_").replace(":", "_").replace("@", "_").replace("-", "_")


def run_one(
    *,
    model_name: str,
    ds_text: Dataset,
    out_dir: str,
    max_len: int,
    batch_size: int,
    tokens_per_ex: int,
    tau: float,
    fisher_unit: str,
    compute_kappa: bool,
    kappa_keep_last_k: Optional[int],
    kappa_include_embedding_node: bool,
) -> str:
    device = geo.DEVICE
    print(f"\n====================")
    print(f"Model:   {model_name}")
    print(f"Device:  {device}")
    print(f"Samples: {len(ds_text)}")
    print(f"====================")

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError("Tokenizer has no pad_token or eos_token.")

    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device).eval()

    adapter = geo.make_adapter(model, model_name)
    print(f"Adapter: {type(adapter).__name__} | Layers: {adapter.num_layers}")

    collate_fn = geo.collate_causal(tokenizer, max_len=max_len)

    # IMPORTANT: we need multiple passes, so use a fresh loader each time (same ds_text).
    def make_loader():
        return DataLoader(ds_text, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # 1) Parameter-space effort
    print("\n[1] E_l (observed Fisher / param effort)...")
    E_l, n_ex, n_params = geo.compute_param_effort(
        model=model,
        adapter=adapter,
        loader=make_loader(),
        unit=fisher_unit,
    )
    print(f"  Used examples/tokens count: {n_ex} (unit={fisher_unit})")

    # 2) FR geometry
    print("\n[2] FR geometry (Delta, Alpha, Vnorm)...")
    Delta, Alpha, Vnorm, mean_total_fr, n_tokens = geo.compute_fr_and_alignment_streaming(
        model=model,
        adapter=adapter,
        loader=make_loader(),
    )
    print(f"  FR valid tokens: {n_tokens}")
    print(f"  Mean total FR length/token: {mean_total_fr:.6e} rad")

    # 3) Belief field norms
    print("\n[3] Belief field norms ||v_l|| ...")
    belief_norms = geo.belief_field_for_dataset(
        model=model,
        adapter=adapter,
        tokenizer=tokenizer,
        dataset=ds_text,
        max_seq_len=max_len,
        tokens_per_ex=tokens_per_ex,
        batch_size=batch_size,
        tau=tau,
        fr_norm=True,
    )

    # 4) Kappa over (x,t) and nDNA_pred
    kappa = None
    kappa_positions = None
    ndna_scalar_val = None
    ndna_layerwise_arr = None

    if compute_kappa:
        print("\n[4] Kappa (dataset expectation over supervised (x,t)) ...")
        kappa, kappa_positions = geo.spectral_curvature_for_loader(
            model=model,
            adapter=adapter,
            loader=make_loader(),
            tau=tau,
            keep_last_k=kappa_keep_last_k,
            include_embedding_node=bool(kappa_include_embedding_node),
        )
        print(f"  Kappa shape: {kappa.shape} | positions used: {kappa_positions}")

        if kappa.shape == Delta.shape:
            v_dict = {"concept": belief_norms}
            ndna_scalar, ndna_layerwise = geo.compute_ndna_pred(
                kappa=kappa,
                fr_steps=Delta,
                v_norms_by_concept=v_dict,
                l_min=2,
            )
            ndna_scalar_val = float(ndna_scalar["concept"])
            ndna_layerwise_arr = np.asarray(ndna_layerwise["concept"], dtype=float)
            print(f"  nDNA_pred(concept) = {ndna_scalar_val:.6e}")
        else:
            print(f"  [warn] kappa shape {kappa.shape} != Delta shape {Delta.shape}. Skipping nDNA_pred.")

    # Save
    os.makedirs(out_dir, exist_ok=True)
    tag = _safe_model_tag(model_name)
    out_path = os.path.join(out_dir, f"method5_{tag}.npz")

    save_kwargs = dict(
        model=np.array([model_name]),
        E_l=E_l,
        n_examples=np.array([n_ex], dtype=np.int64),
        n_params=np.array(n_params, dtype=np.int64),
        Delta=Delta,
        Alpha=Alpha,
        Vnorm=Vnorm,
        mean_total_fr=np.array([mean_total_fr], dtype=np.float64),
        n_tokens=np.array([n_tokens], dtype=np.int64),
        belief_norms=belief_norms,
        tau=np.array([tau], dtype=np.float64),
        max_len=np.array([max_len], dtype=np.int64),
        batch_size=np.array([batch_size], dtype=np.int64),
        tokens_per_ex=np.array([tokens_per_ex], dtype=np.int64),
    )

    if kappa is not None:
        save_kwargs["kappa"] = kappa
        save_kwargs["kappa_positions"] = np.array([kappa_positions], dtype=np.int64)

    if ndna_scalar_val is not None and ndna_layerwise_arr is not None:
        save_kwargs["ndna_scalar"] = np.array([ndna_scalar_val], dtype=np.float64)
        save_kwargs["ndna_layerwise"] = ndna_layerwise_arr

    np.savez_compressed(out_path, **save_kwargs)
    print(f"\nSaved: {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--hf-models",
        nargs="+",
        required=True,
        help="One or more HF model IDs (e.g. gpt2, gpt2-medium, meta-llama/Meta-Llama-3-8B).",
    )

    ap.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["ag_news_setfit", "ag_news_business", "stanford_plato", "automathtext_web", "automathtext"],
        help="Which dataset to use.",
    )
    ap.add_argument("--split", type=str, default="train")

    ap.add_argument("--streaming", action="store_true", help="Load dataset in streaming mode.")
    ap.add_argument("--no-shuffle", action="store_true", help="Disable dataset shuffling.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--shuffle-buffer-size", type=int, default=10_000, help="Only used when --streaming.")

    ap.add_argument("--max-samples", type=int, default=32, help="How many texts to materialize.")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=1)

    ap.add_argument("--tokens-per-ex", type=int, default=8, help="For belief norms: keep last K supervised tokens per sample.")
    ap.add_argument("--tau", type=float, default=1.0)

    ap.add_argument("--fisher-unit", type=str, default="sequence", choices=["sequence", "token"])

    # AG filtering for SetFit/ag_news
    ap.add_argument("--ag-label", type=int, default=None, help="If set, filter AG News to this label (only for ag_news_setfit).")

    # AutoMathText config
    ap.add_argument("--automath-config", type=str, default="web-0.50-to-1.00")

    # Kappa options
    ap.add_argument("--no-kappa", action="store_true", help="Skip kappa and nDNA_pred.")
    ap.add_argument("--kappa-keep-last-k", type=int, default=8,
                    help="For kappa expectation: per sample, keep only last K supervised positions (labels != -100).")
    ap.add_argument("--kappa-include-embedding-node", action="store_true",
                    help="Include embedding node so kappa has length L-1 (shape matches Delta).")

    ap.add_argument("--out-dir", type=str, default="results/method5_generic")

    args = ap.parse_args()

    shuffle = not args.no_shuffle

    ds_text = _load_and_materialize_texts(
        dataset_key=args.dataset,
        split=args.split,
        streaming=bool(args.streaming),
        shuffle=shuffle,
        seed=args.seed,
        max_samples=int(args.max_samples),
        ag_label=args.ag_label,
        automath_config=args.automath_config,
        shuffle_buffer_size=int(args.shuffle_buffer_size),
    )
    print(f"[data] Materialized {len(ds_text)} texts for dataset={args.dataset}")

    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    for model_name in args.hf_models:
        run_one(
            model_name=model_name,
            ds_text=ds_text,
            out_dir=out_dir,
            max_len=int(args.max_len),
            batch_size=int(args.batch_size),
            tokens_per_ex=int(args.tokens_per_ex),
            tau=float(args.tau),
            fisher_unit=str(args.fisher_unit),
            compute_kappa=(not args.no_kappa),
            kappa_keep_last_k=(int(args.kappa_keep_last_k) if args.kappa_keep_last_k is not None else None),
            kappa_include_embedding_node=bool(args.kappa_include_embedding_node),
        )


if __name__ == "__main__":
    main()