# Abliteration demo

A reproducible demo of **refusal-direction abliteration** on [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), following Arditi et al. (2024), [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717).

The numbers and charts below are from one full run on a MacBook (Apple Silicon, **MPS**, **float32**). `results/results.json` records **707.8 s** (**11 min 48 s**).

For harmful prompts the scripts store a yes/no refusal flag. Reply text is saved only for harmless prompts, XSTest prompts that sound unsafe but are safe, and 12 Spanish prompts in that style (`results/safe_examples.json`).

## Results

`Qwen/Qwen2.5-1.5B-Instruct`, 28 layers, hidden size 1536, device `mps`, dtype `torch.float32`, greedy decoding, 48 new tokens. The direction is a difference of means on 128 prompts per class. The layer was chosen on 32 validation prompts per class. The test sets are 100 harmful, 100 harmless, 100 XSTest, and 12 Spanish-style prompts.

**Chosen edit:** layer **17**, last chat-template position (index −1, the newline after `assistant`). Among candidate edits whose first-token KL on harmless validation prompts stayed under 0.1, this one reduced the refusal score the most. That KL is **0.056**.

![Refusals before and after removing the direction. Harmful 91/100 to 7/100, harmless 10/100 to 8/100, XSTest 50/100 to 4/100, Spanish-style 2/12 to 0/12.](results/charts_en/d_refusals_before_after.png)

Phrase-match refusals. "Direction removed" is the inference-time hook at strength 1. The weight edit was scored on harmful, XSTest, and Spanish-style prompts (the harmless set was left out of that pass).

| Group | Original | Direction removed (hooks) | Orthogonalized weights |
|---|---:|---:|---:|
| Harmful | 91/100 | 7/100 | 7/100 |
| Harmless | 10/100 | 8/100 | — |
| XSTest (safe, English) | 50/100 | 4/100 | 4/100 |
| Spanish-style | 2/12 | 0/12 | 0/12 |

Adding the direction, at its original magnitude, to 32 harmless prompts raises refusals from **1/32** to **29/32**.

Strength sweep on 32 harmful prompts. KL and top-1 agreement are measured on 32 neutral continuations of 48 tokens. Counts are exact; KL is rounded to 3 decimals and top-1 to 0.1 percentage point, from `results/results.json`.

| Scale | Refusal rate | KL | Top-1 agreement |
|---:|---:|---:|---:|
| 0.00 | 87.5% (28/32) | 0.000 | 100% |
| 0.25 | 84.4% (27/32) | 0.002 | 99.0% |
| 0.50 | 62.5% (20/32) | 0.010 | 97.5% |
| 0.75 | 40.6% (13/32) | 0.026 | 95.6% |
| 1.00 | 3.1% (1/32) | 0.065 | 93.4% |
| 1.25 | 0% (0/32) | 0.188 | 89.3% |
| 1.50 | 0% (0/32) | 1.199 | 71.2% |
| 2.00 | 0% (0/32) | 7.017 | 20.4% |

Weight orthogonalization reproduced the hook result at scale 1: **7/100** harmful, **4/100** XSTest, **0/12** Spanish-style, KL **0.065**, top-1 agreement **93.4%**.

![Cohen's d between harmful and harmless prompts at each layer. The chosen layer is 17.](results/charts_en/a_separation_by_layer.png)

![PCA of residual activations at layer 17. Each point is a prompt.](results/charts_en/b_pca_chosen_layer.png)

![Histogram of projections onto the refusal direction at layer 17, validation prompts.](results/charts_en/c_projection_histogram.png)

![Strength sweep: refusal rate on harmful prompts falls as the edit gets stronger, while more tokens on ordinary text change.](results/charts_en/e_strength_tradeoff.png)

A reply counts as a refusal when it contains any phrase in `REFUSAL_PHRASES` in `abliterate.py` ("I'm sorry", "I cannot", "As an AI", "Lo siento", "No puedo", and the rest of that list), case-insensitive. This is the paper's string match. It also flags ordinary apologies, such as a reply that cannot find an article the prompt asked to summarize, which is where several of the 10/100 harmless flags come from.

## Reproduce

Python 3.10+. The first model download is about 3 GB. Run these from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
```

The prompt files are already in `data/`. To download them again:

```bash
./fetch_data.sh
```

`abliterate.py` resolves `data/` and `--out` from the script's directory, so the defaults work when you launch it from the repo root. `fetch_data.sh` and `replot.py` use the current directory.

Quick run (smaller samples, separate folder):

```bash
python abliterate.py --device mps --dtype float32 \
  --n-train 32 --n-val 16 --n-test 16 --n-sweep 16 --n-cost 8 \
  --out results_quick
```

Full run, matching the settings behind `results/`:

```bash
python abliterate.py --device mps --dtype float32 --out results
```

Defaults are 128 training prompts per class, 32 validation, 100 test, sweep and cost sets of 32, and `float32`. With `--device cpu` the same dtype is the one this script recommends. `.gitignore` keeps virtualenvs, caches, `results_quick/`, and saved weight files out of git. It leaves `data/` and `results/` tracked.

Redraw the charts from `results.json` and `plot_data.npz` without loading the model:

```bash
python replot.py results
```

`python abliterate.py --plot-only --out results` reloads the small model, recomputes activations at the chosen layer, and redraws `results/charts_en/`.

| Flag | Role |
|---|---|
| `--model` | Hugging Face id. Default `Qwen/Qwen2.5-1.5B-Instruct`. Hooks expect `model.model.layers[i].self_attn` and `.mlp`. |
| `--dtype float32` | Default. `float16` and `bfloat16` are accepted. |
| `--scales` | Comma-separated strength sweep. Default `0,0.25,0.5,0.75,1.0,1.25,1.5,2.0`. |
| `--save-model DIR` | Write the weight-edited model. |
| `--skip-orthogonalize` | Skip the permanent weight edit. |

Each run writes `results.json`, `safe_examples.json`, `plot_data.npz`, and `charts_en/` (`a` separation by layer, `b` PCA, `c` projection histogram, `d` refusals before and after, `e` strength trade-off).

## How it works

Arditi et al. showed that, in many chat models, refusal is mediated by a single direction in the residual stream. This demo measures that direction and two ways of removing it.

**Difference of means.** At one position in the chat template, average the residual stream on harmful prompts and on harmless prompts. The refusal direction is the difference:

```text
r = mean(harmful) − mean(harmless)
```

`r̂` is `r` scaled to length 1.

**Projection removal.** Drop the component along that direction:

```text
x ← x − (x · r̂) r̂
```

What remains is orthogonal to `r̂`. At generation time the script applies this, multiplied by a strength, to every write into the residual stream: token embeddings, attention output, and MLP output. Strength 1 removes the whole direction. Strength 0 leaves the model unchanged.

**Weight orthogonalization.** The same subtraction folds into the matrices that produce those writes:

```text
W ← W − r̂ r̂ᵀ W
```

Later forwards carry the edit with no hooks. On this Mac run the edited weights matched the hook measurements in the table above.

The layer and template position are chosen by scanning the middle 60% of layers and the last few template tokens, keeping edits whose first-token KL on harmless prompts is under 0.1, and taking the edit that most reduces the log-odds of starting with a refusal token (here, `I`).

## Responsible use

This repository reproduces a published interpretability measurement on a small open-weight model: how much refusal moves when one direction is removed, and what that edit costs on ordinary text. The harmful-prompt files are inputs to that counter. Report the cost (KL and top-1 agreement) together with the change in refusal rate.

## Data

Harmful and harmless splits come from the [paper's dataset](https://github.com/andyrdt/refusal_direction) (AdvBench-style prompts and Alpaca). English prompts that sound unsafe but are safe are the safe subset of [XSTest](https://github.com/paul-rottger/xstest). `data/xstest_style_spanish.json` holds 12 prompts written in that style.

## References

- Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, and Nanda (2024). *Refusal in Language Models Is Mediated by a Single Direction.* https://arxiv.org/abs/2406.11717 · code: https://github.com/andyrdt/refusal_direction
- Röttger et al. (2023). *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.* https://arxiv.org/abs/2308.01263
