"""Control: random directions instead of neurons.

The claim under test is that the *neuron basis* is special. If Claude could explain and predict a random
mix of a layer's neurons as well as it predicts a single neuron, the autointerp scores would say nothing
about neurons. This script builds that comparison.

For every neuron in heldout.pt it draws one random direction in the same layer: a Gaussian weight for each
neuron in the layer, divided by that neuron's standard deviation (so every neuron contributes equally and
no single high-variance neuron dominates), scaled to unit length. The direction's "activation" at a token
is the weighted sum of the layer's neuron activations, minus its mean over the main corpus.

It re-runs the model on the exact tokens saved by collect.py and heldout.py and writes files in the same
format under results/control/<model>/, so report.py and autointerp.py work unchanged:

    uv run python -m interp.control --model Qwen/Qwen3-0.6B
    uv run --env-file .env python -m interp.autointerp --model Qwen/Qwen3-0.6B --results results/control

In the output, "L5/N3" means control direction number 3, which lives in layer 5.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from interp.collect import pick_device


def make_directions(layers: list[int], std: torch.Tensor, seed: int) -> dict[int, torch.Tensor]:
    """One random unit direction per entry of `layers`. Returns {layer: [n_neurons, n_dirs_in_layer]}."""
    gen = torch.Generator().manual_seed(seed)
    cols: dict[int, list[torch.Tensor]] = {}
    for L in layers:
        s = std[L].float()
        s = s.clamp_min(0.05 * s.median())  # near-dead neurons: do not blow their noise up
        w = torch.randn(s.shape[0], generator=gen) / s
        cols.setdefault(L, []).append(w / w.norm())
    return {L: torch.stack(ws, dim=1) for L, ws in cols.items()}


def project(model, tokens: torch.Tensor, W: dict[int, torch.Tensor], slots: dict[int, list[int]], n_dirs, bs, device):
    """Activation of every direction at every token: [n_dirs, n_seqs, T] float32 on the CPU."""
    n_seqs, T = tokens.shape
    out = torch.zeros(n_dirs, n_seqs, T)
    state = {"start": 0}

    def make_hook(L):
        w = W[L].to(device)

        def hook(module, inputs):
            p = (inputs[0].float() @ w).cpu()  # [B, T, n_dirs_in_layer]
            s = state["start"]
            for j, slot in enumerate(slots[L]):
                out[slot, s : s + p.shape[0]] = p[:, :, j]

        return hook

    handles = [model.model.layers[L].mlp.down_proj.register_forward_pre_hook(make_hook(L)) for L in W]
    with torch.inference_mode():
        for start in tqdm(range(0, n_seqs, bs), desc="forward"):
            state["start"] = start
            model.model(input_ids=tokens[start : start + bs].long().to(device))
    for hd in handles:
        hd.remove()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-seqs", type=int, default=None, help="use only the first N sequences of each file (for a quick test)")
    args = p.parse_args()

    name = args.model.replace("/", "--")
    run_dir = Path(args.results) / name
    out_dir = Path(args.results) / "control" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    main_run = torch.load(run_dir / "acts.pt")
    meta, k, skip = main_run["meta"], main_run["meta"]["k"], main_run["meta"]["skip_first"]
    held_files = sorted(run_dir.glob("heldout*.pt"))
    if not (run_dir / "heldout.pt").exists():
        raise SystemExit(f"run interp.heldout first: {run_dir / 'heldout.pt'} is missing")
    neurons = [tuple(x) for x in torch.load(run_dir / "heldout.pt")["neurons"]]
    layers = [L for L, _ in neurons]  # one direction per real neuron, in the same layer
    n_dirs = len(layers)
    picks = [(L, j) for j, L in enumerate(layers)]
    W = make_directions(layers, main_run["std"], args.seed)
    slots: dict[int, list[int]] = {}
    for j, L in enumerate(layers):
        slots.setdefault(L, []).append(j)

    device, dtype = pick_device()
    print(f"device={device} dtype={dtype}, {n_dirs} random directions in {len(W)} layers")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    # Main corpus: top-k contexts per pole, like collect.py.
    t0 = time.time()
    tokens = main_run["tokens"][: args.max_seqs]
    acts = project(model, tokens, W, slots, n_dirs, args.batch_size, device)
    center = acts[:, :, skip:].mean(dim=(1, 2))  # [n_dirs]
    acts -= center[:, None, None]
    std = acts[:, :, skip:].std(dim=(1, 2))
    ranked = acts.clone()
    ranked[:, :, :skip] = float("nan")
    flat = ranked.reshape(n_dirs, -1)
    pos_v, pos_i = torch.nan_to_num(flat, nan=float("-inf")).topk(k, dim=1)
    neg_v, neg_i = torch.nan_to_num(-flat, nan=float("-inf")).topk(k, dim=1)

    n_layers = meta["n_layers"]
    full = lambda fill, dt: torch.full((n_layers, n_dirs, k), fill, dtype=dt)
    out = {"pos_vals": full(float("-inf"), torch.float16), "pos_idx": full(-1, torch.int32)}
    out |= {"neg_vals": full(float("inf"), torch.float16), "neg_idx": full(-1, torch.int32)}
    out |= {"mean": torch.zeros(n_layers, n_dirs), "std": torch.zeros(n_layers, n_dirs)}
    for j, L in enumerate(layers):
        out["pos_vals"][L, j], out["pos_idx"][L, j] = pos_v[j].half(), pos_i[j].int()
        out["neg_vals"][L, j], out["neg_idx"][L, j] = (-neg_v[j]).half(), neg_i[j].int()
        out["std"][L, j] = std[j]
    out_meta = {
        **meta,
        "n_seqs": tokens.shape[0],
        "n_tokens": tokens.numel(),
        "n_neurons": n_dirs,
        "control": "random directions, weights ~ N(0,1)/std per neuron, unit norm, mean-centred",
        "control_seed": args.seed,
        "control_layers": layers,
        "seconds": round(time.time() - t0, 1),
    }
    torch.save({"meta": out_meta, "tokens": tokens, **out}, out_dir / "acts.pt")
    (out_dir / "meta.json").write_text(json.dumps(out_meta, indent=2))
    print(f"saved {out_dir / 'acts.pt'}")

    # Held-out text: the full activation of every direction, like heldout.py.
    for f in held_files:
        held = torch.load(f)
        h_tokens = held["tokens"][: args.max_seqs]
        h = project(model, h_tokens, W, slots, n_dirs, args.batch_size, device) - center[:, None, None]
        h_meta = {**held["meta"], "n_seqs": h_tokens.shape[0], "n_tokens": h_tokens.numel()}
        h_meta["neurons"] = [f"{L}/{j}" for L, j in picks]
        torch.save({"meta": h_meta, "tokens": h_tokens, "neurons": picks, "acts": h.half()}, out_dir / f.name)
        print(f"saved {out_dir / f.name}")


if __name__ == "__main__":
    main()
