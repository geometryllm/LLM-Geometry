# ndna

`ndna` is a research toolkit for probing the **internal geometry** of decoder-only language models (GPT-2, LLaMA, Mistral, Gemma, Qwen, DeepSeek, Phi, TinyLlama, GPT-NeoX, Falcon, etc.).

Instead of just measuring loss or accuracy, it computes a set of **layer-wise geometric metrics**:

- **Eₗ (parameter-space effort)**  
  Observed Fisher / squared gradient norm per transformer block.
- **Fisher–Rao step length Δₗ**  
  Average FR distance between consecutive prediction distributions across layers.
- **Alignment αₗ and ‖v̄ₗ‖**  
  Cosine between theoretical “belief push” and the actual change in predictions, plus its norm.
- **Belief vector fields ‖vₗ(c)‖**  
  Per-layer tangent magnitudes for different “concept” datasets.
- **nDNA_pred(c)**  
  A scalar “neural DNA” fingerprint combining curvature, FR length, and belief magnitude.

All metrics are designed to be comparable across models and training runs, and to be used in downstream analysis (e.g. model collapse, fine-tuning, and cross-model comparisons).


## What’s in the repo

- `ndna_lib/geometry.py`  
  Core implementation:
  - Architecture adapters:
    - `GPT2StyleAdapter` (GPT-2 / DialoGPT / Falcon)
    - `LlamaStyleAdapter` (LLaMA, TinyLlama, Mistral, Mixtral, Gemma, Qwen, DeepSeek, Phi, etc.)
    - `GPTNeoXAdapter` (GPT-NeoX / Pythia-style)
  - Layer-wise metrics:
    - `compute_param_effort`
    - `compute_fr_and_alignment_streaming`
    - belief field + nDNA utilities

- `model_zoo.json`  
  Registry of models to probe (`alias → {hf_id, family, enabled}`).

- `plots.py` (optional)  
  Helper functions to plot curvature, FR profiles, belief norms, and nDNA from the saved `.npz` files.


## Typical workflow

## 1. To run Method-5 metrics on one model:

```bash
python -m scripts.run_method5_generic \
  --dataset <dataset> \
  --max-samples 2500 \
  --max-len 512 \
  --batch-size 1 \
  --tokens-per-ex 128 \
  --kappa-keep-last-k 10 \
  --kappa-include-embedding-node \
  --hf-models <model_name>
```
- --dataset : HuggingFace dataset ID or path.

- --max-samples : Maximum number of text samples to process from the dataset (default: 2500). Controls the dataset size for geometry computation.

- --max-len : Maximum sequence length in tokens for each sample (default: 512). Longer sequences capture more context but require more memory.

- --batch-size : Number of samples per batch during geometry computation (default: 1). Increase for faster processing if GPU memory allows.

- --tokens-per-ex : Number of tokens to use per example for Fisher/gradient computation (default: 128). Controls granularity of parameter-space effort measurements.

- --kappa-keep-last-k : For curvature (κ) computation, number of trailing supervised token positions used for estimating κ (default: 10).

- --kappa-include-embedding-node : Include the embedding layer in curvature computation (flag). Adds the embedding transformation to the computational graph.

- --hf-models : HuggingFace model ID or alias from model_zoo.json

This writes a result file under `results/<dataset>` with all layer-wise metrics.

## 2. Create Plots

```python -m scripts.plot```

This creates plots under `plots/`.

## 3. Collapse experiments (`ndna_lib/collapse`)

The `ndna_lib/collapse` subpackage is the **“model breeding / collapse” layer** on top of the geometry core.  
It does three things:

1. Repeatedly fine-tunes a base HF model over several generations (`cross` and `inbreeding` protocols).
2. After each generation, runs **Method-5 geometry on Alpaca**:
   - Fisher–Rao step profile Δₗ across depth
   - Alignment αₗ and belief-push norm ‖v̄ₗ‖ per layer
   - Total FR thermodynamic length `FR_total`
3. Computes **spectral curvature κₗ** across layers using Alpaca prompts.

> In this pipeline, `E_ℓ` (parameter-space effort) is **not** computed by default for collapse runs.  
> The collapse metrics focus on FR geometry + spectral curvature, which are much cheaper for large models.


### 3.1 File layout

Key files under `ndna_lib/collapse`:

- `config.py`
  - Typed configs used by the driver script:
    - `CollapseConfig` – high-level config for a collapse run  
      - `protocol` (cross / inbreeding)  
      - `generations`, `seed`, output dirs, etc.  
      - `breeding` sub-config: dataset id, max steps, LR, max sequence length…
      - `geometry` sub-config: `geom_max_samples`, `geom_batch_size`, etc.
    - `GeometryConfig` – how the geometry pass itself is run  
      - `geom_max_samples`, `geom_max_len`, `geom_batch_size`, `unit`  
      - spectral settings: `spectral_num_prompts`, `spectral_max_tokens`

- `geometry_runner.py`
  - Canonical entry points that **run Method-5 on Alpaca**:
    - `run_method5_unified_on_alpaca(model_path, geom_cfg, dataset_id)`
      - Loads model + tokenizer
      - Builds an Alpaca text dataset
      - Runs `compute_fr_and_alignment_streaming`
      - Returns FR-based metrics (Δₗ, αₗ, ‖v̄ₗ‖, `FR_total`, `n_tokens`)
    - `run_spectral_curvature_on_alpaca(model_path, geom_cfg, dataset_id)`
      - Loads the same model
      - Uses Alpaca instructions as prompts
      - Runs `spectral_curvature_for_prompts`
      - Returns prompt-wise and mean curvature curves
    - `save_geometry_metrics(out_dir, method5, spectral)`
      - Writes:
        - `method5_unified.json`
        - `spectral_curvature.json`

- `protocols.py`
  - Implements **how each new generation’s checkpoint is produced**:
    - `CollapseProtocol` – abstract base strategy
    - `CrossBreedingProtocol`
      - Repeated supervised finetuning on **human Alpaca pairs**.
    - `InbreedingProtocol`
      - Uses current model to generate synthetic Alpaca-style data
      - Fine-tunes next generation on its own outputs.

- `scripts/run_collapse_from_zoo.py`
  - CLI driver that glues everything together:
    - picks models from `model_zoo.json` via `--model-keys`
    - instantiates a protocol (`--protocol cross|inbreeding`)
    - runs G generations
    - runs geometry after each generation
    - writes everything under `--base-run-dir`.


---

### 3.2 High-level pipeline

For each `model_key` and `run_name`, the collapse driver does:

1. **Generation 0 (“base model geometry”)**
   - No training.
   - `run_method5_unified_on_alpaca` on the HF base checkpoint.
   - `run_spectral_curvature_on_alpaca` on the same base checkpoint.
   - Saves metrics under:
     ```text
     <base-run-dir>/<model_key>/<run_name>/gen0/metrics/
       - method5_unified.json
       - spectral_curvature.json
     ```

2. **Generations 1..G (breeding loop)**
   For each `g = 1..generations`:
   1. Take input checkpoint (`gen0` = base HF model, later `gen(g-1)`).
   2. Apply **protocol** to produce a new checkpoint:
      - `CrossBreedingProtocol`:
        - Fine-tunes on `dataset_id` (e.g. `yahma/alpaca-cleaned`).
        - Saves new model under:
          ```text
          <base-run-dir>/<model_key>/<run_name>/gen<g>/model/
          ```
      - `InbreedingProtocol`:
        - Uses current model to generate synthetic Alpaca-style training texts.
        - Fine-tunes on those texts for `max_steps_first` / `max_steps_later`.
   3. Run **geometry** on the new checkpoint:
      - `run_method5_unified_on_alpaca` → FR metrics on Alpaca
      - `run_spectral_curvature_on_alpaca` → curvature on Alpaca prompts
   4. Save metrics under:
      ```text
      <base-run-dir>/<model_key>/<run_name>/gen<g>/metrics/
        - method5_unified.json
        - spectral_curvature.json
      ```

At the end you have a full **collapse trajectory**:
- Generations on the x-axis
- For each generation, per-layer Δₗ / αₗ / ‖v̄ₗ‖ and κₗ curves
- Plus total FR length per token and spectral fingerprints.


---

### 3.3 CLI: `scripts/run_collapse_from_zoo.py`

Basic template:

```bash
python -m scripts.run_collapse_from_zoo \
  --protocol {cross|inbreeding} \
  --model-keys <comma_separated_aliases> \
  --base-run-dir <output_root> \
  --run-name <run_id> \
  --dataset-id yahma/alpaca-cleaned \
  \
  --generations G \
  --max-train-samples N_train \
  --max-steps-first S_first \
  --max-steps-later S_later \
  --lr LR \
  --train-max-seq-len L_train \
  \
  --geom-max-samples N_geom \
  --geom-max-len L_geom \
  --geom-batch-size B_geom \
  --geom-unit sequence \
  --spectral-prompts N_spec \
  --spectral-max-tokens L_spec \
  \
  --seed SEED
