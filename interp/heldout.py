"""Record a few neurons' activations on text the main collection run never saw.

collect.py keeps only each neuron's top-50 contexts, which is what an explanation is written from.
To *test* an explanation you need fresh text, and the neuron's value at every token of it, so you can
ask: does the explanation predict where the neuron fires and where it stays quiet?

This script takes the same random neurons as report.py (same --n and --seed), streams text from further
along the dataset, and saves the full activation of just those neurons.

Usage:
    # fresh text from the same dataset as the main run -> heldout.pt
    uv run python -m interp.heldout --model Qwen/Qwen3-0.6B --n 20 --n-tokens 500000

    # a different dataset entirely -> heldout_<name>.pt
    uv run python -m interp.heldout --name stories --dataset roneneldan/TinyStories
    uv run python -m interp.heldout --name code --dataset codeparrot/codeparrot-clean --text-field content
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from interp.collect import build_sequences, pick_device
from interp.report import pick_neurons


def count_overlap(train_tokens: torch.Tensor, held_tokens: torch.Tensor, window: int = 16) -> int:
    """How many held-out sequences start with a 16-token run that also occurs in the main corpus.

    Should be about zero. Boilerplate (licence notices, navigation text) can legitimately repeat.
    """
    w = np.random.default_rng(0).integers(1, 2**61, size=window, dtype=np.int64)
    stream = train_tokens.numpy().astype(np.int64).reshape(-1)  # consecutive chunks = the original stream
    with np.errstate(over="ignore"):
        train_hashes = np.lib.stride_tricks.sliding_window_view(stream, window) @ w
        held_hashes = held_tokens[:, :window].numpy().astype(np.int64) @ w
    return int(np.isin(held_hashes, train_hashes).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--n", type=int, default=20, help="number of random neurons (same picks as report.py)")
    p.add_argument("--neurons", nargs="*", help="only these neurons, as layer/neuron")
    p.add_argument("--extra", nargs="*", help="neurons you chose, added to the random ones, as layer/neuron")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-tokens", type=int, default=500_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--dataset", default=None, help="a different dataset; default is the main run's")
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--text-field", default="text", help="which field of each example holds the text")
    p.add_argument("--name", default="", help="short label for a different dataset; output is heldout_<name>.pt")
    p.add_argument(
        "--skip-docs",
        type=int,
        default=None,
        help="documents to skip first. Default: 100000 on the main run's dataset (to get past what "
        "collect.py used), 0 on a different dataset",
    )
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    main_run = torch.load(run_dir / "acts.pt")
    meta = main_run["meta"]
    T = meta["seq_len"]
    picks = pick_neurons(meta, args.n, args.seed, args.neurons, args.extra)
    by_layer: dict[int, list[int]] = {}
    for L, n in picks:
        by_layer.setdefault(L, []).append(n)

    device, dtype = pick_device()
    print(f"device={device} dtype={dtype}, {len(picks)} neurons in {len(by_layer)} layers")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    if args.dataset and not args.name:
        raise SystemExit("--dataset needs --name, so the output does not overwrite heldout.pt")
    if args.dataset:
        dataset, config, skip = args.dataset, args.dataset_config, args.skip_docs or 0
    else:
        dataset, config = meta["dataset"].rsplit("/", 1)
        skip = 100_000 if args.skip_docs is None else args.skip_docs
    tokens = build_sequences(tok, dataset, config, T, args.n_tokens // T, skip_docs=skip, text_field=args.text_field)
    n_seqs = tokens.shape[0]
    overlap = count_overlap(main_run["tokens"], tokens)
    print(f"held-out sequences that also appear in the main corpus: {overlap} of {n_seqs}")

    # acts[i] is the activation of picks[i] at every token: [n_seqs, T].
    acts = torch.zeros(len(picks), n_seqs, T, dtype=torch.float16)
    row = {pick: i for i, pick in enumerate(picks)}
    state = {"start": 0}

    def make_hook(L):
        cols = torch.tensor(by_layer[L], device=device)
        rows = [row[(L, n)] for n in by_layer[L]]

        def hook(module, inputs):
            h = inputs[0][:, :, cols].float().cpu()  # [B, T, n_picked_in_layer]
            s = state["start"]
            for j, r in enumerate(rows):
                acts[r, s : s + h.shape[0]] = h[:, :, j].half()

        return hook

    handles = [
        model.model.layers[L].mlp.down_proj.register_forward_pre_hook(make_hook(L)) for L in by_layer
    ]
    t0 = time.time()
    with torch.inference_mode():
        for start in tqdm(range(0, n_seqs, args.batch_size), desc="forward"):
            state["start"] = start
            model.model(input_ids=tokens[start : start + args.batch_size].long().to(device))
    for hd in handles:
        hd.remove()

    out_meta = {
        "model": args.model,
        "dataset": dataset + (f"/{config}" if config else ""),
        "skip_docs": skip,
        "n_seqs": n_seqs,
        "seq_len": T,
        "n_tokens": n_seqs * T,
        "seed": args.seed,
        "neurons": [f"{L}/{n}" for L, n in picks],
        "overlap_with_main_corpus": overlap,
        "device": device,
        "seconds": round(time.time() - t0, 1),
    }
    stem = f"heldout_{args.name}" if args.name else "heldout"
    torch.save({"meta": out_meta, "tokens": tokens, "neurons": picks, "acts": acts}, run_dir / f"{stem}.pt")
    (run_dir / f"{stem}_meta.json").write_text(json.dumps(out_meta, indent=2))
    print(f"saved {run_dir / f'{stem}.pt'}")


if __name__ == "__main__":
    main()
