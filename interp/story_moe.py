"""Ablation story for Inkling 2 Mini (mixture-of-experts): pick, record, mute, show. One run, one model load.

The same four steps as story.py, rewritten for a model where a neuron is (layer, expert, index) and only has
a value on tokens routed to its expert (see collect_moe.py; neuron n = expert * 1152 + index):

  1. pick very specific neurons from the main run by the rule of specific.py   -> specific.json
  2. record them on unseen text, and the normal loss, in one pass
  3. mute each one (set it to its average, in every pass through its layer) and measure the loss change
     where it fires, where it is quiet or not routed, and with a random neuron *of the same expert* muted
                                                                               -> ablation_specific.md
  4. before/after text for the "fires just before token X" neurons             -> demo_L*_N*.md

    uvx modal run modal_inkling.py --script story_moe --args "--per-group 2"
"""

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from interp.collect import build_sequences
from interp.collect_moe import MODEL, load_model, make_recording_forward
from interp.demo import auto_prompts
from interp.specific import modal_share


class Runner:
    """Owns every layer's expert loop: can record chosen neurons and change one neuron."""

    def __init__(self, text, n_tokens_total: int = 0):
        self.record: dict[tuple[int, int], list[tuple[int, int]]] = {}  # (layer, expert) -> [(index, slot)]
        self.edit = None  # (layer, expert, index, "muted" | "reversed", value)
        self.base = 0
        self.hi = self.lo = None  # [n_slots, n_tokens]: largest positive / most negative value over passes; 0 if not routed
        for L, layer in enumerate(text.layers):
            layer.mlp.experts.forward = make_recording_forward(layer.mlp.experts, self._on_acts(L))

    def start_recording(self, picks: list[tuple[int, int, int]], n_tokens: int):
        self.record = {}
        for slot, (L, e, i) in enumerate(picks):
            self.record.setdefault((L, e), []).append((i, slot))
        self.hi, self.lo = torch.zeros(len(picks), n_tokens), torch.zeros(len(picks), n_tokens)

    def _on_acts(self, L):
        def on_acts(e, h, token_idx):
            for i, slot in self.record.get((L, e), ()):
                v, g = h[:, i].float().cpu(), (self.base + token_idx).cpu()
                self.hi[slot, g] = torch.maximum(self.hi[slot, g], v)
                self.lo[slot, g] = torch.minimum(self.lo[slot, g], v)
            ed = self.edit
            if ed is not None and ed[0] == L and ed[1] == e:
                h[:, ed[2]] = ed[4] if ed[3] == "muted" else -h[:, ed[2]]

        return on_acts


def token_loss(model, runner, tokens, bs, desc="") -> torch.Tensor:
    """Next-token loss at every position: [n_seqs, T-1]."""
    out, T = [], tokens.shape[1]
    with torch.inference_mode():
        for s in tqdm(range(0, tokens.shape[0], bs), desc=desc, leave=False):
            x = tokens[s : s + bs].long().cuda()
            runner.base = s * T
            logits = model(input_ids=x).logits[:, :-1].float()
            out.append(F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none").cpu())
    return torch.cat(out)


def select(main_run, text, tok, purity: float, per_group: int) -> list[dict]:
    meta = main_run["meta"]
    n_layers, T, n_per = len(text.layers), meta["seq_len"], meta["n_per_expert"]
    flat = main_run["tokens"].reshape(-1).long()
    cands = []
    for L in range(n_layers):
        with torch.no_grad():
            out_norm = text.layers[L].mlp.experts.down_proj.float().norm(dim=1).reshape(-1).cpu()  # [experts * n_per]
        for pole, key, sign in (("+", "pos", 1), ("-", "neg", -1)):
            idx = main_run[f"{key}_idx"][L].long()
            vals = sign * main_run[f"{key}_vals"][L].float()
            ok = idx >= 0
            # the three passes of a looped layer can put one token in a list three times: ask for 25 different tokens
            distinct = (idx.sort(dim=1).values.diff(dim=1) != 0).sum(1) + 1
            usable = ok.all(1) & (distinct >= 25)
            cur = flat[idx.clamp_min(0)]
            has_next = ok & (idx % T < T - 1)
            nxt = flat[(idx + 1).clamp(0, flat.numel() - 1)]
            size = vals.median(dim=1).values * out_norm
            for kind, ids, mask in (("token", cur, ok), ("next", nxt, has_next)):
                mode, share = modal_share(ids, mask)
                for n in torch.nonzero((share >= purity) & usable).squeeze(1).tolist():
                    cands.append({
                        "layer": L, "neuron": n, "expert": n // n_per, "index": n % n_per, "pole": pole, "kind": kind,
                        "share": round(share[n].item(), 2), "token": tok.decode([mode[n].item()]),
                        "size": round(size[n].item(), 3), "max_act": round(vals[n, 0].item(), 2),
                    })
    print(f"{len(cands)} poles pass purity >= {purity}")
    picks, used = [], set()
    for kind in ("token", "next"):
        for third in range(3):
            lo, hi = third * n_layers // 3, (third + 1) * n_layers // 3
            group = sorted((c for c in cands if c["kind"] == kind and lo <= c["layer"] < hi), key=lambda c: -c["size"])
            kept = 0
            for c in group:
                if (c["layer"], c["neuron"]) in used or kept >= per_group:
                    continue
                used.add((c["layer"], c["neuron"]))
                picks.append(c)
                kept += 1
    picks.sort(key=lambda c: (c["layer"], c["neuron"]))
    for c in picks:
        what = "fires on" if c["kind"] == "token" else "fires before"
        print(f"L{c['layer']}/N{c['neuron']} (expert {c['expert']}) {c['pole']}  {what} {c['token']!r} "
              f"({c['share']:.0%} of top contexts), max {c['max_act']}, size {c['size']}")
    return picks


def ablate_one(model, runner, main_run, c, slot, tokens, clean, valid, n_seqs_each, bs, seed) -> dict:
    L, n, e, i = c["layer"], c["neuron"], c["expert"], c["index"]
    n_per, (n_seqs, T) = main_run["meta"]["n_per_expert"], tokens.shape
    rng = random.Random(f"{seed}/{L}/{n}")
    hi, lo = runner.hi[slot].view(n_seqs, T)[:, : T - 1], runner.lo[slot].view(n_seqs, T)[:, : T - 1]
    max_pos, max_neg = main_run["pos_vals"][L, n, 0].float().item(), -main_run["neg_vals"][L, n, 0].float().item()
    fire = {"+": (hi >= 0.30 * max_pos) & valid, "-": (-lo >= 0.30 * max_neg) & valid}
    quiet = (hi <= 0.05 * max_pos) & (-lo <= 0.05 * max_neg) & valid
    seqs = set(rng.sample(range(n_seqs), min(n_seqs, n_seqs_each)))
    random_seqs = sorted(seqs)
    for mask in fire.values():
        with_fire = torch.nonzero(mask.any(1)).squeeze(1).tolist()
        seqs |= set(rng.sample(with_fire, min(len(with_fire), n_seqs_each)))
    seqs = sorted(seqs)
    idx = torch.tensor(seqs)
    row_of = {s: k for k, s in enumerate(seqs)}
    other = rng.choice([m for m in range(n_per) if m != i])  # control: another neuron of the same expert
    runner.edit = (L, e, i, "muted", main_run["mean"][L, n].item())
    d_target = token_loss(model, runner, tokens[idx], bs, f"L{L}/N{n}") - clean[idx]
    runner.edit = (L, e, other, "muted", main_run["mean"][L, e * n_per + other].item())
    d_other = token_loss(model, runner, tokens[idx], bs, "control") - clean[idx]
    runner.edit = None
    avg = lambda d, m: round(d[m].mean().item(), 5) if m.any() else None
    rr = torch.tensor([row_of[s] for s in random_seqs])
    what = "fires on" if c["kind"] == "token" else "fires just before"
    row = {"layer": L, "neuron": n, "expert": e, "index": i, "control_index": other, "n_seqs": len(seqs),
           "overall": avg(d_target[rr], valid[idx][rr]), "quiet": avg(d_target, quiet[idx]), "poles": {}}
    for pole, mask in fire.items():
        m = mask[idx]
        row["poles"][pole] = {
            "n_fire_tokens": int(m.sum()), "fire": avg(d_target, m), "fire_control": avg(d_other, m),
            "fire_clean_loss": avg(clean[idx], m),
            "explanation": f"[picked by rule] {what} {c['token']!r} in {c['share']:.0%} of top contexts" if pole == c["pole"] else None,
        }
    return row


def demo_one(model, runner, tok, main_run, c, n_prompts, samples, new_tokens, seed) -> list[str]:
    L, n, expect = c["layer"], c["neuron"], c["token"]
    show = lambda s: "`" + s.replace("\n", "⏎").replace("`", "'").replace("|", "/") + "`"
    md = [f"# What the model writes with L{L}/N{n} (expert {c['expert']}, index {c['index']}) changed", "",
          "\"Muted\" sets the neuron to its average value; \"reversed\" multiplies it by -1. "
          f"Sampled column: of {samples} random continuations, how many do not start with {show(expect)}."]
    for prompt in auto_prompts(main_run, c, n_prompts, 48):
        ids = prompt[None].cuda()
        md += ["", f"## {show(tok.decode(prompt))}", "",
               f"| | Top next tokens | Most likely continuation | Sampled: no {show(expect)} | Examples that went wrong |",
               "|---|---|---|---|---|"]
        for mode in ("normal", "muted", "reversed"):
            runner.edit = None if mode == "normal" else (L, c["expert"], c["index"], mode, main_run["mean"][L, n].item())
            gen = torch.Generator(device="cuda").manual_seed(seed)
            x = ids.repeat(samples + 1, 1)  # row 0 is greedy, the rest are sampled
            with torch.inference_mode():
                for step in range(new_tokens):
                    probs = model(input_ids=x).logits[:, -1].float().softmax(-1)
                    if step == 0:
                        v, j = probs[0].topk(3)
                    nxt = torch.multinomial(probs, 1, generator=gen)
                    nxt[0] = probs[0].argmax()
                    x = torch.cat([x, nxt], dim=1)
            runner.edit = None
            top = ", ".join(f"{show(tok.decode([t]))} {p:.1%}" for p, t in zip(v.tolist(), j.tolist()))
            texts = [tok.decode(r[ids.shape[1]:], skip_special_tokens=True) for r in x]
            wrong = [t for t in texts[1:] if not t.startswith(expect)]
            md.append(f"| {mode} | {top} | {show(texts[0])} | {len(wrong)}/{samples} | {'<br>'.join(show(t) for t in wrong[:3])} |")
        print("\n".join(md[-4:]), flush=True)
    return md


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--results", default="results")
    p.add_argument("--purity", type=float, default=0.9)
    p.add_argument("--per-group", type=int, default=2, help="neurons per kind per third of depth (x6 in total)")
    p.add_argument("--n-tokens", type=int, default=200_000, help="held-out tokens")
    p.add_argument("--skip-docs", type=int, default=5000, help="documents skipped to get past the main run's text")
    p.add_argument("--seqs", type=int, default=100, help="sequences per pole and random sequences in the ablation")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--samples", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    main_run = torch.load(run_dir / "acts.pt")
    meta = main_run["meta"]
    assert meta["passes"] == "pooled", "needs a main run with --passes pooled"
    T, skip = meta["seq_len"], meta["skip_first"]
    tok, model, text = load_model(args.model)
    runner = Runner(text)

    picks = select(main_run, text, tok, args.purity, args.per_group)
    (run_dir / "specific.json").write_text(json.dumps(picks, indent=2, ensure_ascii=False))
    nexts = [c for c in picks if c["kind"] == "next"]

    # Preflight: run every later code path once on a tiny input, so a bug costs seconds, not the whole run.
    tiny = main_run["tokens"][:4]
    runner.start_recording([(c["layer"], c["expert"], c["index"]) for c in picks], tiny.numel())
    tiny_clean = token_loss(model, runner, tiny, 4)
    tiny_valid = torch.zeros(4, T - 1, dtype=torch.bool)
    tiny_valid[:, skip:] = True
    ablate_one(model, runner, main_run, picks[0], 0, tiny, tiny_clean, tiny_valid, 2, 4, args.seed)
    if nexts:
        demo_one(model, runner, tok, main_run, nexts[0], 1, 2, 2, args.seed)
    print("preflight ok", flush=True)

    tok.eos_token = "<|endoftext|>"  # document separator, as in collect_moe.py
    dataset, config = meta["dataset"].rsplit("/", 1)
    tokens = build_sequences(tok, dataset, config, T, args.n_tokens // T, skip_docs=args.skip_docs)
    n_seqs = tokens.shape[0]
    valid = torch.zeros(n_seqs, T - 1, dtype=torch.bool)
    valid[:, skip:] = True
    runner.start_recording([(c["layer"], c["expert"], c["index"]) for c in picks], tokens.numel())
    clean = token_loss(model, runner, tokens, args.batch_size, "normal model + recording")
    runner.record = {}
    print(f"normal loss on held-out text: {clean[:, skip:].mean():.3f} nats/token", flush=True)

    rows = []
    with (run_dir / "ablation_specific.jsonl").open("w") as f:
        for slot, c in enumerate(picks):
            row = ablate_one(model, runner, main_run, c, slot, tokens, clean, valid, args.seqs, args.batch_size, args.seed)
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            q = row["poles"][c["pole"]]
            print(f"L{c['layer']}/N{c['neuron']} {c['pole']}: fire {q['fire']} (n={q['n_fire_tokens']}, clean {q['fire_clean_loss']}) "
                  f"control {q['fire_control']}  quiet {row['quiet']}  overall {row['overall']}", flush=True)

    fmt = lambda x: "–" if x is None else f"{x:+.4f}"
    md = ["# Ablation results", "",
          f"{args.model}. Each neuron is replaced by its average value; numbers are the change in next-token loss "
          "(nats per token, muted minus normal) on held-out text. Positive = muting hurt. The control mutes another "
          "neuron of the same expert.", "",
          "| Neuron | Expert | Pole | Firing tokens | Normal loss there | Δ where it fires | Δ same tokens, control | Δ where it is quiet | Δ overall | Explanation |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for pole, q in r["poles"].items():
            md.append(f"| L{r['layer']}/N{r['neuron']} | {r['expert']} | {pole} | {q['n_fire_tokens']} | {fmt(q['fire_clean_loss'])} | "
                      f"{fmt(q['fire'])} | {fmt(q['fire_control'])} | {fmt(r['quiet'])} | {fmt(r['overall'])} | {q['explanation'] or ''} |")
    (run_dir / "ablation_specific.md").write_text("\n".join(md) + "\n")

    for c in nexts:
        out = run_dir / f"demo_L{c['layer']}_N{c['neuron']}.md"
        out.write_text("\n".join(demo_one(model, runner, tok, main_run, c, 5, args.samples, 10, args.seed)) + "\n")
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
