# interp

Are a small LLM's MLP neurons already clean? A small-scale test of
[Neural Networks Are Already Clean](https://already-clean.goodfire.com/) on Qwen3-0.6B (pipeline
development, runs on a Mac) and Qwen3-32B (the model the essay's numbers are about, runs on Modal).
See [PLAN.md](PLAN.md) for the schedule.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

On a Mac this uses Apple's GPU (MPS). The Mac handles small Qwen3-0.6B runs, reports and analysis; full
collection runs go to Modal (below).

## 1. Collect activations

Streams FineWeb-Edu text through the model and keeps, for **every** MLP neuron in every layer, the 50 most
positive and 50 most negative contexts.

```bash
uv run python -m interp.collect --model Qwen/Qwen3-0.6B --n-tokens 5000000 --batch-size 64
```

Output: `results/Qwen--Qwen3-0.6B/acts.pt`.
Lower `--batch-size` if you run out of memory.

On an M4 MacBook Air (32 GB) Qwen3-0.6B runs at about 1,500 tokens/s, so keep local runs small
(`--n-tokens 200000 --batch-size 32` takes about 2 minutes).

### On a Modal cloud GPU

Full runs go here. [`modal_app.py`](modal_app.py) runs the same collector on a Modal L4 (24 GB). Results land in the
`interp-results` Modal volume with the same layout as `results/`.

```bash
uvx modal run --detach modal_app.py --args "--model Qwen/Qwen3-0.6B --n-tokens 5000000 --batch-size 128"
```

```bash
uvx modal volume get interp-results Qwen--Qwen3-0.6B results/
```

Qwen3-32B needs about 64 GB in half precision, so add `--gpu A100-80GB` (or `--gpu H100`) before `--args`
for that run:

```bash
uvx modal run --detach modal_app.py --gpu A100-80GB --args "--model Qwen/Qwen3-32B --n-tokens 5000000 --batch-size 16"
```

A 100K-token smoke run on an A100-80GB at batch 16 ran at about 1,300 tokens/s (77 s of forward passes),
so 5M tokens is roughly 65 minutes. The 32B `acts.pt` is about 1 GB.

`Qwen/Qwen3.8-27B` (dense, 64 layers × 17,408 neurons) runs with the same command and GPU, unchanged: loaded
as a text-only model its MLPs sit at the same place as Qwen3's. Its smoke run did about 1,400 tokens/s.

## 2. Read neurons

```bash
uv run python -m interp.report --model Qwen/Qwen3-0.6B --n 20
```

Writes `results/Qwen--Qwen3-0.6B/report_seed0.md`: 20 random neurons with both poles. Change `--seed` for a different
sample, or pick neurons directly with `--neurons 5/123 20/2048` (layer/neuron).

## 3. Explain and score neurons

Samples 150 neurons per depth group (900 poles), asks an LLM to explain each pole from half of its strongest
contexts, then scores the explanation on the held-out half mixed with random contexts. The rules are in
[PREREG.md](PREREG.md). Needs `ANTHROPIC_API_KEY`.

```bash
uv run python -m interp.autointerp --model Qwen/Qwen3-0.6B --dry-run
```

```bash
uv run python -m interp.autointerp --model Qwen/Qwen3-0.6B --limit 50
```

`--dry-run` prints both prompts and a cost estimate without calling the API. `--limit 50` is a trial. Drop
it for the full run; `--max-usd` (default 5) caps spending. Results go to
`results/<model>/autointerp_seed<seed>.jsonl`, and re-running resumes where it stopped.

## 3. Guess, then test on fresh text

Reading top contexts gives a guess. To check a guess you need text the guess was not made from.

```bash
uv run python -m interp.heldout --model Qwen/Qwen3-0.6B --n 20 --n-tokens 500000
```

Records the full activation of the same 20 neurons as the report (same `--seed`) on 500K tokens from further
along the dataset. About 6 minutes on the Mac. Output: `results/Qwen--Qwen3-0.6B/heldout.pt`.

```bash
uv run --env-file .env python -m interp.autointerp --model Qwen/Qwen3-0.6B --budget 3
```

For each pole, Claude writes an explanation and a label from the top 20 contexts. A second, separate call sees
only the explanation and 16 held-out contexts with one token marked, and says where the neuron fires. Half of
the quiet examples use the same token as a firing example, so naming the token is not enough. The score is
balanced accuracy; guessing gives 50%. Needs `ANTHROPIC_API_KEY` in `.env` (git-ignored). The judge is
`claude-sonnet-5-5` by default. 40 poles cost about $0.92 with `claude-opus-5-5`, and Sonnet is half that
price per token; `--judge` picks another model, `--dry-run` prints the prompts without calling
the API, and re-running skips finished poles.

Output: `results/Qwen--Qwen3-0.6B/autointerp.md` (table) and `autointerp.jsonl` (every test item and answer).

### Your own neurons

`--extra` adds neurons you chose to the random ones (in `interp.heldout` and `interp.report`):

```bash
uv run python -m interp.heldout --model Qwen/Qwen3-0.6B --n 20 --extra 3/42 3/1587 3/2026 10/42 10/1587 10/2026
```

### Unrelated datasets

A stronger test: check the same explanations on text of a different kind. `--name` labels the dataset;
`interp.autointerp --heldout <name>` reuses the explanations already written and only runs the test call.

```bash
uv run python -m interp.heldout --name stories --dataset roneneldan/TinyStories
```

```bash
uv run python -m interp.heldout --name code --dataset codeparrot/codeparrot-clean --text-field content
```

```bash
uv run --env-file .env python -m interp.autointerp --model Qwen/Qwen3-0.6B --heldout stories
```

For the big models, run `interp.heldout` on Modal with `--script heldout` (the main run must already be on
the volume), then download `heldout*.pt` and run `interp.autointerp` locally:

```bash
uvx modal run --detach modal_app.py --gpu A100-80GB --script heldout --args "--model Qwen/Qwen3-32B --batch-size 16"
```

```bash
uvx modal volume get interp-results Qwen--Qwen3-32B/heldout.pt results/Qwen--Qwen3-32B/
```

Pass the same `--n`, `--seed` and `--extra` to every `interp.heldout` run so all datasets cover the same neurons.
Outputs: `autointerp_stories.md`, `autointerp_code.md`. A pole that fires fewer than 3 times in a dataset is
listed as `too_few_heldout_firings` and not scored.

## 4. Control: random directions

Is the neuron basis special, or would any direction look this explainable? `interp.control` builds one random
mix of neurons per picked neuron (same layer) and writes it in the same format under `results/control/`, so
the same scorer runs on it without knowing the difference. Needs `interp.heldout` to have run first.

```bash
uv run python -m interp.control --model Qwen/Qwen3-0.6B
```

```bash
uv run --env-file .env python -m interp.autointerp --model Qwen/Qwen3-0.6B --results results/control
```

For the big models: `uvx modal run modal_app.py --gpu A100-80GB --script control --args "--model Qwen/Qwen3-32B --batch-size 16"`,
then `uvx modal volume get interp-results control/Qwen--Qwen3-32B results/control/`.

## 5. Ablation: mute a neuron

`interp.ablate` replaces one neuron at a time by its average value and measures the change in next-token loss
where the neuron fires, where it is quiet, and on the same firing tokens with a random neuron muted instead.
Runs on the Mac for Qwen3-0.6B (about 2 minutes per neuron). Output: `ablation.md`.

```bash
uv run python -m interp.ablate --model Qwen/Qwen3-0.6B
```

For Qwen3-32B run it on Modal (about an hour on an A100-80GB), after `--script heldout`. Upload
`autointerp.jsonl` first if you want the explanations in the table:

```bash
uvx modal volume put interp-results results/Qwen--Qwen3-32B/autointerp.jsonl Qwen--Qwen3-32B/autointerp.jsonl
```

```bash
uvx modal run --detach modal_app.py --gpu A100-80GB --script ablate --args "--model Qwen/Qwen3-32B --batch-size 16"
```

`interp.specific` picks strong, very specific neurons by rule (one token, or one next token, in 90% of top
contexts). Collect their held-out activations with the list it prints, then ablate them:

```bash
uv run python -m interp.specific --model Qwen/Qwen3-0.6B
```

```bash
uv run python -m interp.heldout --model Qwen/Qwen3-0.6B --name specific --neurons 2/77 17/1307 27/2491
```

```bash
uv run python -m interp.ablate --model Qwen/Qwen3-0.6B --heldout specific
```

### Before and after, as text

`interp.demo` shows the same thing in words: the model's next-token guesses and what it writes with one
neuron normal, muted, and reversed (activation × −1). The defaults are L24/N2290 of Qwen3-0.6B, which fires
just before "://". Takes about a minute on the Mac. Output: `demo_L24_N2290.md`.

```bash
uv run python -m interp.demo --model Qwen/Qwen3-0.6B --neuron 24/2290 --expect "://"
```

For another neuron pass `--prompts` (text ending right where the neuron fires) and `--expect` (how a normal
continuation starts).

### The whole ablation story in one run

`interp.story` runs pick → held-out → ablate → demo in one process, so a big model is loaded once. For
Qwen3-32B on Modal (`--per-group 2` gives 12 neurons):

```bash
uvx modal run --detach modal_app.py --gpu A100-80GB --script story --args "--model Qwen/Qwen3-32B --batch-size 16 --per-group 2"
```

Inkling 2 Mini has its own version, `interp.story_moe`, because its neurons live inside experts:

```bash
uvx modal run --detach modal_inkling.py --script story_moe --args "--per-group 2"
```

## 6. Error bars and outliers

No model and no API calls: bootstrap intervals for every neuron-versus-random-direction score, and a check of
whether the random directions that score well are one neuron in disguise. Output: `results/stats.md`.

```bash
uv run python -m interp.stats
```

## Files

- `interp/collect.py`: hooks the input to each layer's `down_proj` (that input *is* the neuron activations) and keeps a
  running top-k per neuron, so the full activation tensor is never stored.
- `interp/autointerp.py`: LLM explanations and detection scores for a random sample of poles, with a spending cap.
- `interp/heldout.py`: full activations of a few chosen neurons on text the main run never saw.
- `interp/autointerp.py`: Claude explains each pole, then a separate Claude call tests the explanation on held-out text.
- `interp/control.py`: random-direction control, same file format as a real run.
- `interp/ablate.py`: mutes one neuron and measures the loss change where it fires.
- `interp/specific.py`: picks very specific neurons by rule.
- `interp/demo.py`: what the model writes with one neuron normal, muted and reversed.
- `interp/story.py`, `interp/story_moe.py`: pick, record, mute and show in one run (dense models; Inkling 2 Mini).
- `interp/stats.py`: error bars and outlier check for the scores.
- `interp/report.py`: turns `acts.pt` into Markdown, one context per sequence, with the activating token marked ⟦like this⟧.
