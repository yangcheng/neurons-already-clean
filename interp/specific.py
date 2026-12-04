"""Pick neurons that look very specific, by a fixed rule, for ablation.

Random neurons are mostly weak, so muting one rarely shows anything. This picks strong, sharply
specific poles from the main run (no model forward pass, no LLM):

  - "token" poles: the marked token is the same token in at least --purity of the top contexts
    (the neuron detects one token);
  - "next" poles: the token that *follows* is the same in at least --purity of the top contexts
    (the neuron fires when one particular next token is coming, so muting it should hurt that prediction).

Within each kind and each third of the network's depth, poles are ranked by a rough size of their effect
on the layer's output (typical top activation x length of the neuron's output weights), and the top
--per-group are kept.

    uv run python -m interp.specific --model Qwen/Qwen3-0.6B

Writes results/<model>/specific.json and prints the layer/neuron list to pass to interp.heldout --neurons.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def modal_share(ids: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """For each row: the most common id among entries where ok, and its share of the row."""
    ids = ids.masked_fill(~ok, -1)
    mode = torch.mode(ids.masked_fill(~ok, ids.max() + 1), dim=1).values
    share = ((ids == mode[:, None]) & ok).float().sum(1) / ids.shape[1]
    return mode, share


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--purity", type=float, default=0.9)
    p.add_argument("--per-group", type=int, default=3, help="poles kept per kind per third of depth")
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    d = torch.load(run_dir / "acts.pt")
    meta = d["meta"]
    n_layers, n_neurons, T = meta["n_layers"], meta["n_neurons"], meta["seq_len"]
    flat = d["tokens"].reshape(-1).long()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    with torch.no_grad():  # without this every layer's float copy is kept alive for autograd
        out_norm = torch.stack([l.mlp.down_proj.weight.float().norm(dim=0).cpu() for l in model.model.layers])  # [L, N]

    cands = []
    for pole, key, sign in (("+", "pos", 1), ("-", "neg", -1)):
        idx = d[f"{key}_idx"].long().reshape(n_layers * n_neurons, -1)
        vals = sign * d[f"{key}_vals"].float().reshape(n_layers * n_neurons, -1)
        ok = idx >= 0
        cur = flat[idx.clamp_min(0)]
        has_next = ok & (idx % T < T - 1)
        nxt = flat[(idx + 1).clamp(0, flat.numel() - 1)]
        size = vals.median(dim=1).values * out_norm.reshape(-1)
        for kind, ids, mask in (("token", cur, ok), ("next", nxt, has_next)):
            mode, share = modal_share(ids, mask)
            for g in torch.nonzero(share >= args.purity).squeeze(1).tolist():
                L, n = divmod(g, n_neurons)
                cands.append({
                    "layer": L, "neuron": n, "pole": pole, "kind": kind, "share": round(share[g].item(), 2),
                    "token": tok.decode([mode[g].item()]), "size": round(size[g].item(), 3),
                    "max_act": round(vals[g, 0].item(), 2),
                })
    print(f"{len(cands)} poles pass purity >= {args.purity}")

    picks, used = [], set()
    for kind in ("token", "next"):
        for third in range(3):
            lo, hi = third * n_layers // 3, (third + 1) * n_layers // 3
            group = sorted((c for c in cands if c["kind"] == kind and lo <= c["layer"] < hi), key=lambda c: -c["size"])
            kept = 0
            for c in group:
                if (c["layer"], c["neuron"]) in used:
                    continue
                used.add((c["layer"], c["neuron"]))
                picks.append(c)
                kept += 1
                if kept >= args.per_group:
                    break
    picks.sort(key=lambda c: (c["layer"], c["neuron"]))
    (run_dir / "specific.json").write_text(json.dumps(picks, indent=2, ensure_ascii=False))
    for c in picks:
        what = "fires on" if c["kind"] == "token" else "fires before"
        print(f"L{c['layer']}/N{c['neuron']} {c['pole']}  {what} {c['token']!r} ({c['share']:.0%} of top contexts), max {c['max_act']}, size {c['size']}")
    print(" ".join(f"{c['layer']}/{c['neuron']}" for c in picks))


if __name__ == "__main__":
    main()
