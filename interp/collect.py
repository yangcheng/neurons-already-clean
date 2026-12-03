"""Collect the top- and bottom-activating contexts for every MLP neuron in a model.

What is a "neuron" here?
    Each transformer layer has an MLP. In Qwen3 (a SwiGLU MLP) it computes

        h      = silu(gate_proj(x)) * up_proj(x)    # shape [..., intermediate_size]
        output = down_proj(h)

    Each element of `h` is one neuron. We read `h` with a forward *pre*-hook on
    `down_proj`: the hook sees down_proj's input, which is exactly `h`.

    Because of the `* up_proj(x)` term, h can be strongly positive OR strongly
    negative. So each neuron has two "poles", and we track both:
      pos pole = contexts where h is most positive
      neg pole = contexts where h is most negative

Output: results/<model-slug>/acts.pt with the token ids of every sequence plus
the top-k / bottom-k (value, token-index) pairs for every neuron in every layer.
Use report.py to read it.

Usage:
    uv run python -m interp.collect --model Qwen/Qwen3-0.6B --n-tokens 1_000_000
"""

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def build_sequences(
    tok, dataset: str, config: str | None, seq_len: int, n_seqs: int, skip_docs: int = 0, text_field: str = "text"
) -> torch.Tensor:
    """Stream documents, concatenate them with EOS between docs, and cut into fixed-length chunks.

    skip_docs skips that many documents first (heldout.py uses it to get text the main run never saw).
    """
    ds = load_dataset(dataset, name=config, split="train", streaming=True)
    if skip_docs:
        ds = ds.skip(skip_docs)
    buf: list[int] = []
    seqs: list[list[int]] = []
    pbar = tqdm(total=n_seqs, desc="tokenizing")
    for ex in ds:
        buf.extend(tok(ex[text_field])["input_ids"])
        buf.append(tok.eos_token_id)
        while len(buf) >= seq_len and len(seqs) < n_seqs:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
            pbar.update(1)
        if len(seqs) >= n_seqs:
            break
    pbar.close()
    return torch.tensor(seqs, dtype=torch.int32)


class RunningTopK:
    """Keeps the k largest values (and where they occurred) for every neuron, updated batch by batch.

    We never store the full activation tensor; that would be n_tokens x n_layers x n_neurons floats.
    """

    def __init__(self, n_layers: int, n_neurons: int, k: int, device: str):
        self.k = k
        self.vals = torch.full((n_layers, n_neurons, k), float("-inf"), device=device)
        self.idx = torch.full((n_layers, n_neurons, k), -1, dtype=torch.long, device=device)

    def update(self, layer: int, acts: torch.Tensor, base_index: int):
        # acts: [n_tokens_in_batch, n_neurons]. Row r is global token index base_index + r.
        kk = min(self.k, acts.shape[0])
        v, i = acts.topk(kk, dim=0)  # [kk, n_neurons]
        cat_v = torch.cat([self.vals[layer], v.T], dim=1)
        cat_i = torch.cat([self.idx[layer], i.T + base_index], dim=1)
        top = cat_v.topk(self.k, dim=1)
        self.vals[layer] = top.values
        self.idx[layer] = cat_i.gather(1, top.indices)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--n-tokens", type=int, default=1_000_000)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--k", type=int, default=50, help="contexts kept per pole per neuron")
    p.add_argument(
        "--skip-first",
        type=int,
        default=1,
        help="ignore the first N positions of each sequence (position 0 often has huge 'attention sink' activations)",
    )
    p.add_argument("--out", default="results")
    args = p.parse_args()

    device, dtype = pick_device()
    print(f"device={device} dtype={dtype}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    layers = model.model.layers
    n_layers = len(layers)
    n_neurons = layers[0].mlp.down_proj.in_features
    print(f"{args.model}: {n_layers} layers x {n_neurons} neurons = {n_layers * n_neurons:,} neurons")

    n_seqs = args.n_tokens // args.seq_len
    tokens = build_sequences(tok, args.dataset, args.dataset_config, args.seq_len, n_seqs)
    n_seqs = tokens.shape[0]

    pos = RunningTopK(n_layers, n_neurons, args.k, device)
    neg = RunningTopK(n_layers, n_neurons, args.k, device)  # stores -h, so "largest" = most negative
    # Simple per-neuron statistics, useful later (e.g. how often a neuron fires).
    stat_dtype = torch.float32 if device == "mps" else torch.float64  # MPS has no float64
    s_sum = torch.zeros(n_layers, n_neurons, device=device, dtype=stat_dtype)
    s_sumsq = torch.zeros_like(s_sum)
    s_count = 0

    T = args.seq_len
    keep = torch.ones(T, dtype=torch.bool, device=device)
    keep[: args.skip_first] = False
    state = {"base": 0}

    def make_hook(layer_idx):
        def hook(module, inputs):
            h = inputs[0].float()  # [B, T, n_neurons]
            B = h.shape[0]
            h = h.reshape(B * T, n_neurons)
            mask = keep.repeat(B)  # [B*T]
            hp = h.masked_fill(~mask[:, None], float("-inf"))
            hn = (-h).masked_fill(~mask[:, None], float("-inf"))
            pos.update(layer_idx, hp, state["base"])
            neg.update(layer_idx, hn, state["base"])
            hk = h[mask].to(stat_dtype)
            s_sum[layer_idx] += hk.sum(0)
            s_sumsq[layer_idx] += (hk * hk).sum(0)

        return hook

    handles = [layer.mlp.down_proj.register_forward_pre_hook(make_hook(i)) for i, layer in enumerate(layers)]

    t0 = time.time()
    with torch.inference_mode():
        for start in tqdm(range(0, n_seqs, args.batch_size), desc="forward"):
            batch = tokens[start : start + args.batch_size].long().to(device)
            state["base"] = start * T
            # model.model = transformer body only; skips the big vocab projection we don't need.
            model.model(input_ids=batch)
            s_count += batch.shape[0] * int(keep.sum())
    for hd in handles:
        hd.remove()
    elapsed = time.time() - t0

    mean = (s_sum / s_count).float()
    std = (s_sumsq / s_count - (s_sum / s_count) ** 2).clamp_min(0).sqrt().float()

    out_dir = Path(args.out) / args.model.replace("/", "--")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model,
        "dataset": f"{args.dataset}/{args.dataset_config}",
        "n_seqs": n_seqs,
        "seq_len": T,
        "n_tokens": n_seqs * T,
        "k": args.k,
        "skip_first": args.skip_first,
        "n_layers": n_layers,
        "n_neurons": n_neurons,
        "device": device,
        "seconds": round(elapsed, 1),
    }
    torch.save(
        {
            "meta": meta,
            "tokens": tokens,
            "pos_vals": pos.vals.cpu().half(),
            "pos_idx": pos.idx.cpu().int(),
            "neg_vals": (-neg.vals).cpu().half(),  # back to real (negative) values
            "neg_idx": neg.idx.cpu().int(),
            "mean": mean.cpu(),
            "std": std.cpu(),
        },
        out_dir / "acts.pt",
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out_dir / 'acts.pt'} ({elapsed:.0f}s forward)")


if __name__ == "__main__":
    main()
