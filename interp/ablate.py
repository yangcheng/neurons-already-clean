"""Mute one neuron at a time and measure what the model loses.

autointerp.py asks what makes a neuron fire. This asks the other question: does the neuron matter?
For each neuron in heldout.pt, the neuron is replaced by its average value (mean ablation) and the
model's next-token loss is compared with the untouched model on the same held-out text.

If a neuron does one specific job, muting it should hurt the prediction right where it fires and
leave quiet tokens alone. Two comparisons make that visible:
  - firing tokens vs quiet tokens of the same neuron;
  - the same firing tokens when a *random other neuron in the same layer* is muted instead.

Usage (Qwen3-0.6B on a Mac, about an hour for 32 neurons):
    uv run python -m interp.ablate --model Qwen/Qwen3-0.6B

Output: results/<model>/ablation.jsonl and ablation.md. Loss is in nats per token; "Δ" is muted minus normal,
so positive means muting made the prediction worse.
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from interp.collect import pick_device


def token_loss(model, tokens: torch.Tensor, bs: int, device, desc: str = "") -> torch.Tensor:
    """Next-token loss at every position: [n_seqs, T-1]; entry t is the loss of predicting token t+1."""
    out = []
    with torch.inference_mode():
        for s in tqdm(range(0, tokens.shape[0], bs), desc=desc, leave=False):
            x = tokens[s : s + bs].long().to(device)
            logits = model(input_ids=x).logits[:, :-1].float()
            out.append(F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").cpu())
    return torch.cat(out)


class Mute:
    """Context manager: replace neuron n of layer L by a constant value."""

    def __init__(self, model, L: int, n: int, value: float):
        def hook(module, inputs):
            h = inputs[0].clone()
            h[:, :, n] = value
            return (h,)

        self.handle = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--heldout", default="", help="name of another held-out file (heldout_<name>.pt)")
    p.add_argument("--neurons", nargs="*", help="subset of heldout.pt's neurons, as layer/neuron")
    p.add_argument("--max-fire-seqs", type=int, default=150, help="sequences with firing tokens used, per pole")
    p.add_argument("--n-random-seqs", type=int, default=150, help="random sequences, for the overall effect")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    main_run = torch.load(run_dir / "acts.pt")
    stem = f"_{args.heldout}" if args.heldout else ""
    held = torch.load(run_dir / f"heldout{stem}.pt")
    skip, n_neurons = main_run["meta"]["skip_first"], main_run["meta"]["n_neurons"]
    tokens = held["tokens"]
    n_seqs, T = tokens.shape
    explained = {}
    if (run_dir / "autointerp.jsonl").exists():
        for line in (run_dir / "autointerp.jsonl").read_text().splitlines():
            r = json.loads(line)
            explained[(r["layer"], r["neuron"], r["pole"])] = r
    if (run_dir / "specific.json").exists():  # neurons picked by interp.specific: describe them by their token
        for c in json.loads((run_dir / "specific.json").read_text()):
            what = "fires on" if c["kind"] == "token" else "fires just before"
            text = f"[picked by rule] {what} {c['token']!r} in {c['share']:.0%} of top contexts"
            explained.setdefault((c["layer"], c["neuron"], c["pole"]), {"label": "picked", "explanation": text})

    device, dtype = pick_device()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    cache = run_dir / f"heldout{stem}_clean_loss.pt"
    if cache.exists():
        clean = torch.load(cache)
    else:
        clean = token_loss(model, tokens, args.batch_size, device, "normal model")
        torch.save(clean, cache)
    print(f"normal loss on held-out text: {clean[:, skip:].mean():.3f} nats/token")

    out_path = run_dir / f"ablation{stem}.jsonl"
    rows = [json.loads(line) for line in out_path.read_text().splitlines()] if out_path.exists() else []
    done = {(r["layer"], r["neuron"]) for r in rows}
    wanted = {tuple(map(int, s.split("/"))) for s in args.neurons} if args.neurons else None
    valid = torch.zeros(n_seqs, T - 1, dtype=torch.bool)  # positions with a next token, past the skipped start
    valid[:, skip:] = True

    for i, (L, n) in enumerate(held["neurons"]):
        if (L, n) in done or (wanted and (L, n) not in wanted):
            continue
        rng = random.Random(f"{args.seed}/{L}/{n}")
        a = held["acts"][i].float()[:, : T - 1]  # activation at the position whose next-token loss we measure
        max_pos = main_run["pos_vals"][L, n, 0].float().item()
        max_neg = -main_run["neg_vals"][L, n, 0].float().item()
        fire = {"+": (a >= 0.30 * max_pos) & valid, "-": (-a >= 0.30 * max_neg) & valid}
        quiet = (a <= 0.05 * max_pos) & (-a <= 0.05 * max_neg) & valid

        seqs = set(rng.sample(range(n_seqs), args.n_random_seqs))
        random_seqs = sorted(seqs)
        for mask in fire.values():
            with_fire = torch.nonzero(mask.any(1)).squeeze(1).tolist()
            seqs |= set(rng.sample(with_fire, min(len(with_fire), args.max_fire_seqs)))
        seqs = sorted(seqs)
        idx = torch.tensor(seqs)
        row_of = {s: k for k, s in enumerate(seqs)}

        mean = main_run["mean"][L, n].item()
        other = rng.choice([m for m in range(n_neurons) if m != n])  # control: a random neuron, same layer
        with Mute(model, L, n, mean):
            d_target = token_loss(model, tokens[idx], args.batch_size, device, f"L{L}/N{n}") - clean[idx]
        with Mute(model, L, other, main_run["mean"][L, other].item()):
            d_other = token_loss(model, tokens[idx], args.batch_size, device, f"L{L}/N{other} (control)") - clean[idx]

        avg = lambda d, m: round(d[m].mean().item(), 5) if m.any() else None
        rand_rows = torch.tensor([row_of[s] for s in random_seqs])
        row = {
            "layer": L,
            "neuron": n,
            "control_neuron": other,
            "n_seqs": len(seqs),
            "clean_loss": round(clean[idx][valid[idx]].mean().item(), 4),
            "overall": avg(d_target[rand_rows], valid[idx][rand_rows]),
            "overall_control": avg(d_other[rand_rows], valid[idx][rand_rows]),
            "quiet": avg(d_target, quiet[idx]),
            "poles": {},
        }
        for pole, mask in fire.items():
            m = mask[idx]
            e = explained.get((L, n, pole), {})
            row["poles"][pole] = {
                "n_fire_tokens": int(m.sum()),
                "fire": avg(d_target, m),
                "fire_control": avg(d_other, m),
                "fire_clean_loss": avg(clean[idx], m),
                "label": e.get("label"),
                "explanation": e.get("explanation"),
            }
        rows.append(row)
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        fp, fn = row["poles"]["+"], row["poles"]["-"]
        print(f"L{L}/N{n}: fire+ {fp['fire']} (n={fp['n_fire_tokens']})  fire- {fn['fire']} (n={fn['n_fire_tokens']})  "
              f"quiet {row['quiet']}  overall {row['overall']}")

    fmt = lambda x: "–" if x is None else f"{x:+.4f}"
    md = [
        "# Ablation results",
        "",
        f"{args.model}. Each neuron is replaced by its average value; numbers are the change in next-token loss "
        "(nats per token, muted minus normal) on held-out text. Positive = muting hurt.",
        "",
        "| Neuron | Pole | Firing tokens | Δ where it fires | Δ same tokens, random neuron muted | Δ where it is quiet | Δ overall | Explanation |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for pole, q in r["poles"].items():
            ex = (q["explanation"] or "").replace("|", "/").replace("\n", " ")[:160]
            md.append(
                f"| L{r['layer']}/N{r['neuron']} | {pole} | {q['n_fire_tokens']} | {fmt(q['fire'])} | "
                f"{fmt(q['fire_control'])} | {fmt(r['quiet'])} | {fmt(r['overall'])} | {ex} |"
            )
    (run_dir / f"ablation{stem}.md").write_text("\n".join(md) + "\n")
    print(f"wrote {run_dir / f'ablation{stem}.md'}")


if __name__ == "__main__":
    main()
