# interp

Are a small LLM's MLP neurons already clean? A small-scale test of
[Neural Networks Are Already Clean](https://already-clean.goodfire.com/) on the Qwen3 family.
See [PLAN.md](PLAN.md) for the schedule.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

On Linux with an NVIDIA GPU this installs a CUDA build of PyTorch. On a Mac it uses Apple's GPU (MPS).

## 1. Collect activations

Streams FineWeb-Edu text through the model and keeps, for **every** MLP neuron in every layer, the 50 most
positive and 50 most negative contexts.

```bash
uv run python -m interp.collect --model Qwen/Qwen3-0.6B --n-tokens 5000000 --batch-size 64
```

Output: `results/Qwen--Qwen3-0.6B/acts.pt`. Same command with `--model Qwen/Qwen3-1.7B` for the larger model.
On a 4090 you can raise `--batch-size`; lower it if you run out of memory.

## 2. Read neurons

```bash
uv run python -m interp.report --model Qwen/Qwen3-0.6B --n 20
```

Writes `results/Qwen--Qwen3-0.6B/report_seed0.md`: 20 random neurons with both poles. Change `--seed` for a different
sample, or pick neurons directly with `--neurons 5/123 20/2048` (layer/neuron).

## Files

- `interp/collect.py`: hooks the input to each layer's `down_proj` (that input *is* the neuron activations) and keeps a
  running top-k per neuron, so the full activation tensor is never stored.
- `interp/report.py`: turns `acts.pt` into Markdown, one context per sequence, with the activating token marked ⟦like this⟧.
