"""One run that produces an ablation story for a model: pick, record, mute, show.

Runs four steps in one process so a big model is loaded only once (loading Qwen3-32B takes minutes of
paid GPU time):

  1. interp.specific   pick very specific neurons by rule            -> specific.json
  2. interp.heldout    their activations on unseen text              -> heldout_specific.pt
  3. interp.ablate     mute each one, measure the loss change        -> ablation_specific.md
  4. interp.demo       before/after text for the "fires before X"    -> demo_L*_N*.md
                       neurons

Needs the main run (acts.pt) of that model.

    uv run python -m interp.story --model Qwen/Qwen3-0.6B --per-group 1 --n-tokens 100000
    uvx modal run modal_app.py --gpu A100-80GB --script story --args "--model Qwen/Qwen3-32B --batch-size 16"
"""

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoModelForCausalLM

from interp import ablate, demo, heldout, specific
from interp.collect import pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--per-group", type=int, default=2, help="neurons per kind per third of depth (x6 in total)")
    p.add_argument("--n-tokens", type=int, default=300_000, help="held-out tokens")
    p.add_argument("--seqs", type=int, default=100, help="sequences per pole and random sequences in the ablation")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    # Load once: every step below asks for the model by name and gets this one.
    device, dtype = pick_device()
    load, loaded = AutoModelForCausalLM.from_pretrained, {}

    def load_once(name, **kwargs):
        if name not in loaded:
            loaded[name] = load(name, dtype=dtype).to(device).eval()
        return loaded[name]

    AutoModelForCausalLM.from_pretrained = load_once

    common = ["--model", args.model, "--results", args.results]
    bs = ["--batch-size", str(args.batch_size)]

    def step(module, *argv):
        print(f"\n=== {module.__name__} {' '.join(argv)}", flush=True)
        sys.argv = [module.__name__, *common, *argv]
        module.main()

    step(specific, "--per-group", str(args.per_group))
    run_dir = Path(args.results) / args.model.replace("/", "--")
    picks = [f"{c['layer']}/{c['neuron']}" for c in json.loads((run_dir / "specific.json").read_text())]
    step(heldout, "--name", "specific", "--neurons", *picks, "--n-tokens", str(args.n_tokens), *bs)
    step(ablate, "--heldout", "specific", "--max-fire-seqs", str(args.seqs), "--n-random-seqs", str(args.seqs), *bs)
    step(demo, "--auto")


if __name__ == "__main__":
    main()
