"""Collect the top- and bottom-activating contexts for every MLP neuron in Inkling 2 Mini.

Same idea as collect.py, for a mixture-of-experts (MoE) model with looped layers. Read collect.py first.

How this model's MLP differs from Qwen3's
    A dense model has one MLP per layer and every token goes through all of it. Here each of the 24
    layers has 128 small MLPs called experts. A router scores the 128 experts for every token and sends
    the token to the best 8 only. Inside one expert the computation is the familiar gated product:

        gate, up = split(gate_up_proj[e] @ x)                     # each 1152 wide
        h        = cap4(gate) * sigmoid(gate) * cap25(up)         # cap_c(v) = c * tanh(v / c)
        output   = sum over the token's 8 experts of  routing_weight[e] * (down_proj[e] @ h)

    Without the caps, h would be silu(gate) * up, exactly Qwen3's neuron. The caps are soft limits:
    cap4 keeps the linear part of the gate within +-4, cap25 keeps `up` within +-25, so |h| <= 100.

What is a "neuron" here?
    One element of h: (layer, expert, index), 24 x 128 x 1152 = 3,538,944 neurons. We record h after
    the caps and before the routing weight, because that is the value down_proj[e] reads. To keep the
    file readable by report.py, a layer's neurons are numbered  n = expert * 1152 + index
    (so n // 1152 is the expert and n % 1152 the position inside it).

Two things that are new compared to a dense model
    1. A neuron only has a value on the tokens routed to its expert (about 8/128 = 6% of tokens on
       average; some experts get far more, some far fewer). Top-k, mean and std are over those routed
       tokens only. `count` in the output says how many tokens each expert saw.
    2. Layers 6-17 run three times per token with the same weights ("passes"). A neuron is defined by
       its weights, so by default (--passes pooled) the three passes share one top-k list per neuron,
       and `pos_pass` / `neg_pass` record which pass (0, 1, 2) each kept context came from. The same
       token can therefore appear up to three times in one list. --passes separate keeps one list per
       layer visit instead (48 rows instead of 24; meta["rows"] maps each row to [layer, pass]).

How we read h
    The stock code computes h inside a loop over experts, so there is no single module to hook.
    Instead we replace each layer's `experts.forward` with our own copy of that loop that also records
    h. Before collecting, we check that the model's output with our copy matches the original.

Output: results/<model-slug>/acts.pt, same keys as collect.py (`meta`, `tokens`, `pos_vals`, `pos_idx`,
`neg_vals`, `neg_idx`, `mean`, `std`, values shaped [rows, 147456, k]) plus `count` [rows, 128] and,
in pooled mode, `pos_pass` / `neg_pass`. Neurons whose expert saw no tokens have -inf/+inf values,
index -1 and NaN mean; report.py skips those entries.

Usage (on Modal; about 64 GB of GPU memory at batch 128):
    uvx modal run modal_inkling.py --args "--n-tokens 100000 --batch-size 128"
"""

import argparse
import inspect as pyinspect
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from interp.collect import build_sequences

MODEL = "thinkingmachines/Inkling-2-Mini"


def load_model(model_id: str):
    """Returns (tokenizer, full model, text decoder). Needs transformers >= 5.24 (first with `inkling2_loop`).

    The checkpoint stores expert weights in 4-bit (NVFP4) and 8-bit (MXFP8) formats. transformers
    converts them to ordinary bfloat16 while loading, so afterwards this is a normal PyTorch model.
    """
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    t0 = time.time()
    model = AutoModelForMultimodalLM.from_pretrained(model_id, device_map={"": 0}).eval()
    print(f"loaded in {time.time() - t0:.0f}s, GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB")
    # The text decoder alone: skips the vision tower and the big vocabulary projection we don't need.
    text = [m for m in model.modules() if type(m).__name__ == "Inkling2LoopTextModel"][0]
    return tok, model, text


class MoeTopK:
    """Running top-k per neuron, like collect.RunningTopK, but updated one expert at a time.

    `rows` is the number of top-k lists per neuron position: 24 (pooled) or 48 (one per layer visit).
    """

    def __init__(self, rows: int, n_neurons: int, k: int, track_pass: bool, device: str):
        self.k = k
        self.vals = torch.full((rows, n_neurons, k), float("-inf"), device=device)
        self.idx = torch.full((rows, n_neurons, k), -1, dtype=torch.int32, device=device)
        self.passes = torch.zeros((rows, n_neurons, k), dtype=torch.uint8, device=device) if track_pass else None

    def update(self, row: int, sl: slice, acts: torch.Tensor, gidx: torch.Tensor, pass_idx: int):
        # acts: [n_routed_tokens, n_per_expert] for one expert; gidx: global token index of each row.
        # sl: where this expert's neurons sit inside the layer's flat neuron axis.
        v, i = acts.topk(min(self.k, acts.shape[0]), dim=0)  # [kk, n_per_expert]
        cat_v = torch.cat([self.vals[row, sl], v.T], dim=1)
        cat_i = torch.cat([self.idx[row, sl], gidx[i].T], dim=1)
        top = cat_v.topk(self.k, dim=1)
        self.vals[row, sl] = top.values
        self.idx[row, sl] = cat_i.gather(1, top.indices)
        if self.passes is not None:
            new_p = torch.full_like(i.T, pass_idx, dtype=torch.uint8)
            cat_p = torch.cat([self.passes[row, sl], new_p], dim=1)
            self.passes[row, sl] = cat_p.gather(1, top.indices)


def make_recording_forward(ex, on_acts):
    """A copy of Inkling2LoopExperts.forward that hands every expert's activations to `on_acts`.

    ex: the layer's `mlp.experts` module (weights gate_up_proj [128, 2*1152, 2304], down_proj [128, 2304, 1152]).
    on_acts(expert, h, token_idx) is called once per expert that received tokens (or is None: just compute).
    """
    n_experts = ex.num_experts

    def forward(hidden_states, top_k_index, top_k_weights):
        # hidden_states [N, 2304] (N = batch * seq_len tokens), top_k_index / top_k_weights [N, 8].
        N, top_k = top_k_index.shape
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        # Sort the N*8 (token, expert) pairs by expert, so each expert's tokens are one contiguous slice.
        flat_expert = top_k_index.reshape(-1)
        order = flat_expert.argsort(stable=True)
        token_of = torch.arange(N, device=hidden_states.device).repeat_interleave(top_k)[order]
        weight_of = top_k_weights.reshape(-1)[order]
        counts = torch.bincount(flat_expert, minlength=n_experts).tolist()
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            token_idx = token_of[start : start + c]
            h = ex._apply_gate(F.linear(hidden_states[token_idx], ex.gate_up_proj[e]))  # [c, 1152]: the neurons
            if on_acts is not None:
                on_acts(e, h, token_idx)
            y = F.linear(h, ex.down_proj[e]) * weight_of[start : start + c, None]
            out.index_add_(0, token_idx, y.float())
            start += c
        return out.to(hidden_states.dtype)

    return forward


def inspect_model(model_id: str):
    """Print how the model is put together. No collection."""
    import collections
    import re

    import transformers

    print("transformers", transformers.__version__, "torch", torch.__version__)
    tok, model, text = load_model(model_id)
    print(type(model))
    for n, m in model.named_children():
        print(" ", n, type(m).__name__, "->", [(n2, type(m2).__name__) for n2, m2 in m.named_children()][:20])

    # Parameters grouped by name pattern (layer numbers replaced by N), with count, dtype, shape, device.
    groups = collections.OrderedDict()
    total = collections.Counter()
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        key = re.sub(r"\.\d+\.", ".N.", name)
        c = groups[key][0] if key in groups else 0
        groups[key] = (c + 1, str(p.dtype), tuple(p.shape), str(p.device))
        total[str(p.dtype)] += p.numel() * p.element_size()
    for k, v in groups.items():
        print(v, k)
    print("bytes by dtype:", {k: f"{v / 1e9:.2f} GB" for k, v in total.items()})

    print(text.layers[0])
    print(text.layers[6].mlp)
    ex = text.layers[6].mlp.experts
    print("experts forward:", ex.forward)
    print(pyinspect.getsource(type(ex).forward))
    print("text config:", text.config)
    print("hf_quantizer:", getattr(model, "hf_quantizer", None))

    ids = tok("The capital of France is", return_tensors="pt")["input_ids"].cuda()
    print("ids", ids.tolist(), "eos", tok.eos_token_id, "bos", tok.bos_token_id, "pad", tok.pad_token_id)
    with torch.inference_mode():
        out = model(input_ids=ids)
        h = text(input_ids=ids).last_hidden_state
    print("next-token guesses:", [tok.decode([t]) for t in out.logits[0, -1].float().topk(5).indices.tolist()])
    print("text model output", h.shape, h.dtype, "finite", bool(torch.isfinite(h.float()).all()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL)
    p.add_argument("--inspect", action="store_true", help="print the model structure and exit")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--dataset-config", default="sample-10BT")
    p.add_argument("--n-tokens", type=int, default=100_000)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--k", type=int, default=50, help="contexts kept per pole per neuron")
    p.add_argument("--skip-first", type=int, default=1, help="ignore the first N positions of each sequence")
    p.add_argument(
        "--passes",
        choices=["pooled", "separate"],
        default="pooled",
        help="looped layers run 3 times per token: one top-k list per neuron (pooled) or one per pass (separate)",
    )
    p.add_argument("--out", default="results")
    args = p.parse_args()

    if args.inspect:
        return inspect_model(args.model)

    device = "cuda"
    tok, model, text = load_model(args.model)
    cfg = text.config
    layers = text.layers
    n_layers = len(layers)
    ex0 = layers[0].mlp.experts
    n_experts, n_per = ex0.num_experts, ex0.intermediate_dim
    n_neurons = n_experts * n_per
    loop_start, loop_end, n_passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
    print(
        f"{args.model}: {n_layers} layers x {n_experts} experts x {n_per} = {n_layers * n_neurons:,} neurons; "
        f"layers {loop_start}-{loop_end - 1} run {n_passes} times"
    )

    # Which output row a (layer, pass) visit writes to.
    pooled = args.passes == "pooled"
    if pooled:
        rows = [[L, None] for L in range(n_layers)]
        row_of = lambda L, ps: L
    else:
        # Rows in the order the model runs them: layers before the loop, then each pass, then the rest.
        rows = (
            [[L, 0] for L in range(loop_start)]
            + [[L, ps] for ps in range(n_passes) for L in range(loop_start, loop_end)]
            + [[L, 0] for L in range(loop_end, n_layers)]
        )
        lookup = {(L, ps): i for i, (L, ps) in enumerate(rows)}
        row_of = lambda L, ps: lookup[(L, ps)]
    n_rows = len(rows)

    # Documents are separated by <|endoftext|>. (This tokenizer's eos_token is a chat end-of-turn marker,
    # which is not what plain web text would have between documents.)
    tok.eos_token = "<|endoftext|>"
    n_seqs = args.n_tokens // args.seq_len
    tokens = build_sequences(tok, args.dataset, args.dataset_config, args.seq_len, n_seqs)
    n_seqs = tokens.shape[0]
    T = args.seq_len

    # ---- check that our copy of the expert loop gives the same model output as the original ----
    # Run the unmodified model once and save, for every call of every layer's experts, the inputs and the
    # output. Then feed the same inputs to our copy and compare. Comparing one call at a time (instead of
    # the final model output) matters: bfloat16 rounding differences are tiny per call but grow over 48
    # layer visits, so the final outputs differ visibly even when both versions are correct.
    captured = []

    def capture(module, inputs, output):
        captured.append((module, inputs, output))

    with torch.inference_mode():
        probe = tokens[:4].long().to(device)
        hs = [layer.mlp.experts.register_forward_hook(capture) for layer in layers]
        ref = text(input_ids=probe).last_hidden_state.float()
        for hd in hs:
            hd.remove()
        worst = 0.0
        for module, inputs, output in captured:
            ours = make_recording_forward(module, None)(*inputs).float()
            rel = ((ours - output.float()).norm() / output.float().norm()).item()
            worst = max(worst, rel)
        for layer in layers:
            layer.mlp.experts.forward = make_recording_forward(layer.mlp.experts, None)
        end = text(input_ids=probe).last_hidden_state.float()
    end_rel = ((end - ref).norm() / ref.norm()).item()
    print(
        f"forward check over {len(captured)} expert calls: worst relative error {worst:.2e}; "
        f"end-to-end relative difference {end_rel:.2e}"
    )
    del captured
    if not worst < 0.02:
        raise SystemExit("our expert loop does not reproduce the original forward; stopping")

    # ---- recording state ----
    pos = MoeTopK(n_rows, n_neurons, args.k, pooled, device)
    neg = MoeTopK(n_rows, n_neurons, args.k, pooled, device)  # stores -h, so "largest" = most negative
    s_sum = torch.zeros(n_rows, n_neurons, device=device, dtype=torch.float64)
    s_sumsq = torch.zeros_like(s_sum)
    s_count = torch.zeros(n_rows, n_experts, device=device, dtype=torch.int64)  # routed tokens per expert
    keep = torch.ones(T, dtype=torch.bool, device=device)
    keep[: args.skip_first] = False
    state = {"base": 0, "keep": None, "visits": [0] * n_layers}

    def make_on_acts(L):
        def on_acts(e, h, token_idx):
            # h: [tokens routed to expert e, n_per]. Called once per expert per visit of layer L.
            ps = state["visits"][L]  # 0, 1 or 2: which pass through this layer we are in
            row = row_of(L, ps)
            m = state["keep"][token_idx]  # drop skipped positions
            h = h[m].float()
            if h.shape[0] == 0:
                return
            gidx = (state["base"] + token_idx[m]).int()
            sl = slice(e * n_per, (e + 1) * n_per)
            pos.update(row, sl, h, gidx, ps)
            neg.update(row, sl, -h, gidx, ps)
            hd = h.double()
            s_sum[row, sl] += hd.sum(0)
            s_sumsq[row, sl] += (hd * hd).sum(0)
            s_count[row, e] += h.shape[0]

        return on_acts

    def count_visit(L):
        # Runs after each call of layer L's MLP, so the next call of the same layer is the next pass.
        def hook(module, inputs, output):
            state["visits"][L] += 1

        return hook

    handles = []
    for L, layer in enumerate(layers):
        layer.mlp.experts.forward = make_recording_forward(layer.mlp.experts, make_on_acts(L))
        handles.append(layer.mlp.register_forward_hook(count_visit(L)))

    t0 = time.time()
    with torch.inference_mode():
        for start in tqdm(range(0, n_seqs, args.batch_size), desc="forward"):
            batch = tokens[start : start + args.batch_size].long().to(device)
            state["base"] = start * T
            state["keep"] = keep.repeat(batch.shape[0])
            state["visits"] = [0] * n_layers
            text(input_ids=batch)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    for hd in handles:
        hd.remove()
    expected = [n_passes if loop_start <= L < loop_end else 1 for L in range(n_layers)]
    assert state["visits"] == expected, f"layer visits {state['visits']} != expected {expected}"
    n_tok = n_seqs * T
    print(f"{n_tok:,} tokens in {elapsed:.0f}s = {n_tok / elapsed:,.0f} tokens/s")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

    # Mean and std over the tokens each expert actually saw (NaN if it saw none).
    cnt = s_count.repeat_interleave(n_per, dim=1).double()  # [rows, n_neurons]
    mean = s_sum / cnt
    std = (s_sumsq / cnt - mean**2).clamp_min(0).sqrt()
    seen = (s_count > 0).float().mean().item()
    filled = (pos.idx[:, :, -1] >= 0).float().mean().item()
    print(f"experts that saw at least one token: {seen:.1%}; neurons with a full top-{args.k} list: {filled:.1%}")

    out_dir = Path(args.out) / args.model.replace("/", "--")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model": args.model,
        "dataset": f"{args.dataset}/{args.dataset_config}",
        "n_seqs": n_seqs,
        "seq_len": T,
        "n_tokens": n_tok,
        "k": args.k,
        "skip_first": args.skip_first,
        "n_layers": n_rows,  # what report.py indexes by; equals the number of rows, see `rows`
        "n_neurons": n_neurons,  # per row; neuron n = expert * n_per_expert + index
        "n_experts": n_experts,
        "n_per_expert": n_per,
        "experts_per_token": cfg.num_experts_per_tok,
        "passes": args.passes,
        "rows": rows,  # row -> [layer, pass]; pass is null when passes are pooled
        "loop": {"start": loop_start, "end": loop_end, "num_passes": n_passes},
        "device": device,
        "seconds": round(elapsed, 1),
    }
    save = {
        "meta": meta,
        "tokens": tokens,
        "pos_vals": pos.vals.cpu().half(),
        "pos_idx": pos.idx.cpu(),
        "neg_vals": (-neg.vals).cpu().half(),  # back to real (negative) values
        "neg_idx": neg.idx.cpu(),
        "mean": mean.float().cpu(),
        "std": std.float().cpu(),
        "count": s_count.cpu(),
    }
    if pooled:
        save["pos_pass"] = pos.passes.cpu()
        save["neg_pass"] = neg.passes.cpu()
    torch.save(save, out_dir / "acts.pt")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {out_dir / 'acts.pt'}")


if __name__ == "__main__":
    main()
