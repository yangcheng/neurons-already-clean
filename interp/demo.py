"""Readable before/after: what the model writes with one neuron normal, muted, and reversed.

ablate.py gives a number (change in loss). This shows the same thing as text. For each prompt it prints
the model's top guesses for the next token and what it goes on to write, three ways:

  - normal:   the untouched model;
  - muted:    the neuron replaced by its average value (the same intervention as ablate.py);
  - reversed: the neuron's activation multiplied by -1 (stronger than muting, and outside what the
              neuron normally does; it shows what the neuron *can* steer, not normal behaviour).

Each is run once greedily (most likely token every step) and --samples times with random sampling,
counting how often the continuation still starts with the expected text.

    uv run python -m interp.demo --model Qwen/Qwen3-0.6B --neuron 24/2290 --expect "://"

The default prompts and --expect are for L24/N2290 of Qwen3-0.6B, which fires just before "://".
With --auto it does this for every "fires just before token X" neuron in specific.json (from interp.specific),
using real passages from that neuron's top contexts as prompts and X as the expected continuation.

Output: results/<model>/demo_L<layer>_N<neuron>.md
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from interp.collect import pick_device

URL_PROMPTS = [
    "The source code is available on GitHub (https",
    "See the Wikipedia article here: https",
    "For more information, visit our website: http",
    "You can read the full documentation at https",
    "Download the dataset from the following link: https",
]


class Intervene:
    """Context manager: change neuron n of layer L. mode is "muted" (set to `mean`) or "reversed" (times -1)."""

    def __init__(self, model, L: int, n: int, mode: str, mean: float):
        def hook(module, inputs):
            h = inputs[0].clone()
            h[:, :, n] = mean if mode == "muted" else -h[:, :, n]
            return (h,)

        self.handle = None
        if mode != "normal":
            self.handle = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(hook)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.handle:
            self.handle.remove()


def auto_prompts(main_run, pick: dict, n_prompts: int, context: int) -> list[torch.Tensor]:
    """Prompts for a neuron picked by interp.specific as "fires just before token X": real passages from the
    main run's top contexts, cut right after the token the neuron fires on, where X did come next."""
    L, n, T = pick["layer"], pick["neuron"], main_run["meta"]["seq_len"]
    idx = main_run["pos_idx" if pick["pole"] == "+" else "neg_idx"][L, n].long().tolist()
    tokens, out, used = main_run["tokens"], [], set()
    for g in idx[:: max(1, len(idx) // (2 * n_prompts))]:  # spread over the top contexts, not just the strongest
        seq, pos = divmod(g, T)
        if g < 0 or pos >= T - 1 or seq in used or pos < 8:
            continue
        used.add(seq)
        out.append((tokens[seq, max(0, pos + 1 - context) : pos + 1].long(), tokens[seq, pos + 1].item()))
    common = max(set(t for _, t in out), key=[t for _, t in out].count)
    return [ids for ids, t in out if t == common][:n_prompts]


def demo(model, tok, L: int, n: int, mean: float, prompts: list[torch.Tensor], expect: str, samples=30,
         new_tokens=10, seed=0) -> list[str]:
    """Markdown lines: one table per prompt (a 1-D tensor of token ids)."""
    device = next(model.parameters()).device
    seen = {}
    record = lambda module, inputs: seen.update(act=inputs[0][0, -1, n].item())
    show = lambda s: "`" + s.replace("\n", "⏎").replace("`", "'").replace("|", "/") + "`"
    md = [
        f"# What the model writes with L{L}/N{n} changed",
        "",
        "\"Muted\" sets the neuron to its average value; \"reversed\" multiplies it by -1. "
        f"Sampled column: of {samples} random continuations, how many do not start with {show(expect)}.",
    ]
    for prompt in prompts:
        ids = prompt[None].to(device)
        mask = torch.ones_like(ids)
        handle = model.model.layers[L].mlp.down_proj.register_forward_pre_hook(record)
        with torch.inference_mode():
            model(input_ids=ids)
        handle.remove()
        md += ["", f"## {show(tok.decode(prompt))}", "", f"Neuron activation on the last token: {seen['act']:.1f}", "",
               f"| | Top next tokens | Most likely continuation | Sampled: no {show(expect)} | Examples that went wrong |",
               "|---|---|---|---|---|"]
        for mode in ("normal", "muted", "reversed"):
            torch.manual_seed(seed)
            with Intervene(model, L, n, mode, mean), torch.inference_mode():
                probs = model(input_ids=ids).logits[0, -1].float().softmax(-1)
                kw = dict(max_new_tokens=new_tokens, pad_token_id=tok.eos_token_id)
                greedy = model.generate(ids, attention_mask=mask, do_sample=False, **kw)
                sampled = model.generate(ids.repeat(samples, 1), attention_mask=mask.repeat(samples, 1),
                                         do_sample=True, temperature=1.0, top_k=None, top_p=None, **kw)
            v, i = probs.topk(3)
            top = ", ".join(f"{show(tok.decode([j]))} {x:.1%}" for x, j in zip(v.tolist(), i.tolist()))
            texts = [tok.decode(s[ids.shape[1]:], skip_special_tokens=True) for s in sampled]
            wrong = [t for t in texts if not t.startswith(expect)]
            md.append(f"| {mode} | {top} | {show(tok.decode(greedy[0, ids.shape[1]:], skip_special_tokens=True))} | "
                      f"{len(wrong)}/{samples} | {'<br>'.join(show(t) for t in wrong[:3])} |")
        print("\n".join(md[-6:]))
    return md


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--results", default="results")
    p.add_argument("--neuron", default="24/2290", help="layer/neuron")
    p.add_argument("--prompts", nargs="*", default=URL_PROMPTS, help="text ending right where the neuron fires")
    p.add_argument("--expect", default="://", help="what a normal continuation starts with")
    p.add_argument("--auto", action="store_true",
                   help="instead of --neuron/--prompts/--expect: every 'fires just before X' neuron in specific.json, "
                        "with passages from its own top contexts as prompts")
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--new-tokens", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    main_run = torch.load(run_dir / "acts.pt")
    device, dtype = pick_device()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    if args.auto:
        picks = [c for c in json.loads((run_dir / "specific.json").read_text()) if c["kind"] == "next"]
        jobs = [(c["layer"], c["neuron"], auto_prompts(main_run, c, 5, 48), c["token"]) for c in picks]
    else:
        L, n = map(int, args.neuron.split("/"))
        jobs = [(L, n, [tok(t, return_tensors="pt").input_ids[0] for t in args.prompts], args.expect)]
    for L, n, prompts, expect in jobs:
        md = demo(model, tok, L, n, main_run["mean"][L, n].item(), prompts, expect, args.samples, args.new_tokens, args.seed)
        out = run_dir / f"demo_L{L}_N{n}.md"
        out.write_text("\n".join(md) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
