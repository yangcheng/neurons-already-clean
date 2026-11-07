"""Write a readable Markdown report of neurons' top- and bottom-activating contexts.

Usage:
    # 20 random neurons
    uv run python -m interp.report --model Qwen/Qwen3-0.6B --n 20
    # specific neurons, written as layer/neuron
    uv run python -m interp.report --model Qwen/Qwen3-0.6B --neurons 5/123 20/2048

In each context the activating token is wrapped in ⟦ ⟧ and newlines appear as ⏎.
Only one context per sequence is shown, so a single repetitive document can't fill the list.
"""

import argparse
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer


def render_context(tok, seq: list[int], t: int, before: int, after: int) -> str:
    parts = []
    for j in range(max(0, t - before), min(len(seq), t + after + 1)):
        s = tok.decode([seq[j]]).replace("\n", "⏎")
        parts.append(f"⟦{s}⟧" if j == t else s)
    return "".join(parts)


def pole_lines(tok, tokens, vals, idx, T, show, before, after):
    lines, seen = [], set()
    for v, gi in zip(vals.tolist(), idx.tolist()):
        if gi < 0 or v in (float("inf"), float("-inf")):
            continue
        s, t = divmod(gi, T)
        if s in seen:
            continue
        seen.add(s)
        lines.append(f"{v:+8.3f} | {render_context(tok, tokens[s].tolist(), t, before, after)}")
        if len(lines) >= show:
            break
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--n", type=int, default=20, help="number of random neurons")
    p.add_argument("--neurons", nargs="*", help="specific neurons as layer/neuron")
    p.add_argument("--show", type=int, default=12, help="contexts shown per pole")
    p.add_argument("--before", type=int, default=24)
    p.add_argument("--after", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    d = torch.load(run_dir / "acts.pt")
    meta, tokens = d["meta"], d["tokens"]
    T = meta["seq_len"]
    tok = AutoTokenizer.from_pretrained(args.model)

    if args.neurons:
        picks = [tuple(map(int, s.split("/"))) for s in args.neurons]
    else:
        rng = random.Random(args.seed)
        picks = sorted(
            (rng.randrange(meta["n_layers"]), rng.randrange(meta["n_neurons"])) for _ in range(args.n)
        )

    out = [
        f"# Neuron report: {meta['model']}",
        "",
        f"{meta['n_tokens']:,} tokens of {meta['dataset']}. Seed {args.seed}. "
        "The activating token is wrapped in ⟦ ⟧; ⏎ is a newline.",
        "",
        "Before reading the contexts, guess what the neuron does from the + pole alone, then check the − pole.",
        "",
    ]
    for L, n in picks:
        mean, std = d["mean"][L, n].item(), d["std"][L, n].item()
        out += [f"## L{L}/N{n}", "", f"mean {mean:+.3f}, std {std:.3f}", "", "**+ pole** (most positive)", "", "```text"]
        out += pole_lines(tok, tokens, d["pos_vals"][L, n], d["pos_idx"][L, n], T, args.show, args.before, args.after)
        out += ["```", "", "**− pole** (most negative)", "", "```text"]
        out += pole_lines(tok, tokens, d["neg_vals"][L, n], d["neg_idx"][L, n], T, args.show, args.before, args.after)
        out += ["```", "", "My guess: ", ""]

    path = Path(args.out) if args.out else run_dir / f"report_seed{args.seed}.md"
    path.write_text("\n".join(out))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
