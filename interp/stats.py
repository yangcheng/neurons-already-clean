"""Error bars and outliers for the guess-then-test scores. No model, no API calls.

1. Error bars. For every model and dataset: mean balanced accuracy of neurons and of random directions
   with a 95% bootstrap interval, and the interval of the gap. Neurons (not poles) are resampled, because
   the two poles of one neuron are not independent.

2. Outliers. A random direction that scores well is either a real counter-example to "the neuron basis is
   special", or it is one neuron in disguise: at its strongest tokens most of its value comes from a single
   neuron having an extreme moment. For each control pole this estimates that share: at each of the
   direction's top contexts, (largest single-neuron contribution) / (direction's activation). It only knows
   a neuron's value at a token if the token is among that neuron's own top-50, so the share is a lower bound.

    uv run python -m interp.stats

Output: results/stats.md
"""

import argparse
import json
import random
from pathlib import Path

import torch

from interp.control import make_directions

MODELS = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-32B", "Qwen/Qwen3.8-27B"]
DATASETS = [("", "same source"), ("_stories", "TinyStories"), ("_code", "Python code")]


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if isinstance(r.get("score"), dict) and r["score"].get("balanced_accuracy") is not None]


def by_neuron(rows: list[dict]) -> list[list[float]]:
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault((r["layer"], r["neuron"]), []).append(r["score"]["balanced_accuracy"])
    return list(groups.values())


def boot(groups_a, groups_b, n=10_000, seed=0):
    """Mean of each, and of a - b, with 2.5% and 97.5% bootstrap bounds (resampling neurons)."""
    rng = random.Random(seed)
    mean = lambda gs: sum(map(sum, gs)) / sum(map(len, gs))
    draws = []
    for _ in range(n):
        a, b = mean(rng.choices(groups_a, k=len(groups_a))), mean(rng.choices(groups_b, k=len(groups_b)))
        draws.append((a, b, a - b))
    out = []
    for j, point in enumerate((mean(groups_a), mean(groups_b), mean(groups_a) - mean(groups_b))):
        xs = sorted(d[j] for d in draws)
        out.append((point, xs[int(0.025 * n)], xs[int(0.975 * n)]))
    return out


def single_neuron_share(run_dir: Path, ctl_dir: Path, top: int = 20) -> dict[tuple, float]:
    """{(layer, direction, pole): median over the direction's top contexts of the largest one-neuron share}."""
    main_run, ctl = torch.load(run_dir / "acts.pt"), torch.load(ctl_dir / "acts.pt")
    layers = ctl["meta"]["control_layers"]
    W = make_directions(layers, main_run["std"], ctl["meta"]["control_seed"])  # {layer: [n_neurons, n_dirs_in_layer]}
    col, seen, out = {}, {}, {}
    for j, L in enumerate(layers):
        col[j] = seen.get(L, 0)
        seen[L] = col[j] + 1
    for L in sorted(set(layers)):
        # every (token, neuron, value) the main run kept for this layer
        idx = torch.cat([main_run["pos_idx"][L], main_run["neg_idx"][L]], dim=1).long()  # [n_neurons, 2k]
        val = torch.cat([main_run["pos_vals"][L], main_run["neg_vals"][L]], dim=1).float()
        for j in [j for j, l in enumerate(layers) if l == L]:
            contrib = (val - main_run["mean"][L][:, None]) * W[L][:, col[j]][:, None]  # signed, per kept entry
            for pole, key, sign in (("+", "pos", 1), ("-", "neg", -1)):
                shares = []
                for g, v in zip(ctl[f"{key}_idx"][L, j, :top].tolist(), ctl[f"{key}_vals"][L, j, :top].float().tolist()):
                    hit = idx == g
                    best = (sign * contrib[hit]).max().item() if hit.any() else 0.0
                    shares.append(max(best, 0.0) / abs(v))
                out[(L, j, pole)] = sorted(shares)[len(shares) // 2]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    args = p.parse_args()
    root = Path(args.results)
    pct = lambda t: f"{t[0]:.0%} ({t[1]:.0%}–{t[2]:.0%})"
    pts = lambda t: f"{100 * t[0]:+.0f} ({100 * t[1]:+.0f} to {100 * t[2]:+.0f})"

    md = ["# Error bars and outliers", "", "## Balanced accuracy, with 95% bootstrap intervals", "",
          "Guessing gives 50%. Gap is in percentage points; an interval that excludes 0 means the gap is not chance.", "",
          "| Model | Text | Neurons | Random directions | Gap | Poles scored |", "|---|---|---|---|---|---|"]
    for model in MODELS:
        slug = model.replace("/", "--")
        for stem, label in DATASETS:
            a, b = load(root / slug / f"autointerp{stem}.jsonl"), load(root / "control" / slug / f"autointerp{stem}.jsonl")
            if not a or not b:
                continue
            na, nb, gap = boot(by_neuron(a), by_neuron(b))
            md.append(f"| {model} | {label} | {pct(na)} | {pct(nb)} | {pts(gap)} | {len(a)} / {len(b)} |")

    md += ["", "## Are high-scoring random directions one neuron in disguise?", "",
           "Share = at the direction's strongest tokens, the part of its value that comes from one single neuron "
           "(median over its top 20 contexts; a lower bound). Same-source text.", "",
           "| Model | Random-direction poles | Median share, score ≥ 75% | Median share, score < 75% | Poles with share ≥ 50%: mean score | Poles with share < 50%: mean score |",
           "|---|---|---|---|---|---|"]
    detail = []
    for model in MODELS:
        slug = model.replace("/", "--")
        rows = load(root / "control" / slug / "autointerp.jsonl")
        if not rows:
            continue
        share = single_neuron_share(root / slug, root / "control" / slug)
        pairs = [(share[(r["layer"], r["neuron"], r["pole"])], r["score"]["balanced_accuracy"], r) for r in rows]
        med = lambda xs: f"{sorted(xs)[len(xs) // 2]:.0%} (n={len(xs)})" if xs else "–"
        avg = lambda xs: f"{sum(xs) / len(xs):.0%} (n={len(xs)})" if xs else "–"
        md.append(f"| {model} | {len(pairs)} | {med([s for s, b, _ in pairs if b >= 0.75])} | "
                  f"{med([s for s, b, _ in pairs if b < 0.75])} | {avg([b for s, b, _ in pairs if s >= 0.5])} | "
                  f"{avg([b for s, b, _ in pairs if s < 0.5])} |")
        detail += ["", f"### {model}: random directions scoring ≥ 75%", "", "| Direction | Score | One-neuron share | Label | Explanation |", "|---|---|---|---|---|"]
        for s, b, r in sorted(pairs, key=lambda t: -t[1]):
            if b >= 0.75:
                ex = r["explanation"].replace("|", "/").replace("\n", " ")[:200]
                detail.append(f"| L{r['layer']}/D{r['neuron']} {r['pole']} | {b:.0%} | {s:.0%} | {r['label']} | {ex} |")
        low = sorted(load(root / slug / "autointerp.jsonl"), key=lambda r: r["score"]["balanced_accuracy"])[:8]
        detail += ["", f"### {model}: the 8 lowest-scoring real neurons", "", "| Neuron | Score | Label | Explanation |", "|---|---|---|---|"]
        for r in low:
            ex = r["explanation"].replace("|", "/").replace("\n", " ")[:200]
            detail.append(f"| L{r['layer']}/N{r['neuron']} {r['pole']} | {r['score']['balanced_accuracy']:.0%} | {r['label']} | {ex} |")
    (root / "stats.md").write_text("\n".join(md + detail) + "\n")
    print("\n".join(md))
    print(f"\nwrote {root / 'stats.md'}")


if __name__ == "__main__":
    main()
