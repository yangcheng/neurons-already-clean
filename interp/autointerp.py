"""Have Claude guess what each neuron pole does, then test the guess on text it has not seen.

Two separate Claude calls per pole, so the test is fair:

  1. EXPLAIN. Claude sees the pole's top contexts from the main run (acts.pt) and writes a short
     explanation plus a label: one_job / two_related_jobs / unrelated_mixture / unclear.

  2. TEST. A fresh call sees ONLY that explanation, plus contexts from held-out text (heldout.pt) with
     one token marked in each. Some are places where the neuron really fired strongly, some are places
     where it stayed quiet. Claude says yes or no for each. It never sees the activations.

Quiet examples come in two kinds:
  - random:     any quiet token. Easy; an explanation only has to name the right kind of token.
  - same-token: the SAME token as one of the firing examples, in a place where the neuron stayed quiet.
                Hard; the explanation has to say what about the context matters.

Score = balanced accuracy = (share of firing examples caught + share of quiet examples rejected) / 2.
Guessing gives 50%.

Usage:
    uv run python -m interp.heldout    --model Qwen/Qwen3-0.6B --n 20      # once, makes heldout.pt
    uv run python -m interp.autointerp --model Qwen/Qwen3-0.6B --dry-run   # show the prompts, no API call
    uv run python -m interp.autointerp --model Qwen/Qwen3-0.6B --budget 3  # needs ANTHROPIC_API_KEY

Testing the same explanations on a different dataset (made with `interp.heldout --name stories ...`):
    uv run python -m interp.autointerp --model Qwen/Qwen3-0.6B --heldout stories
This reuses the explanations already in autointerp.jsonl, so only the TEST call is made, and writes
autointerp_stories.jsonl / .md.

Results: results/<model-slug>/autointerp.jsonl (one line per pole; re-running skips finished poles)
and autointerp.md (a table to read).
"""

import argparse
import json
import random
from pathlib import Path

import anthropic
import torch
from transformers import AutoTokenizer

from interp.report import render_context

# USD per million tokens (input, output). Output includes Claude's thinking tokens.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

LABELS = ["one_job", "two_related_jobs", "unrelated_mixture", "unclear"]

EXPLAIN_SYSTEM = """You are helping audit single neurons in a language model's MLP layers.

You will see the text contexts where one neuron fires most strongly in one direction (one "pole"). In \
each context exactly one token is wrapped in ⟦ ⟧: that is the token on which the neuron fired. The \
number before each context is the activation. ⏎ is a newline. Text after the marked token is shown \
only for readability; the model had not read it yet, although a neuron can fire in anticipation of \
what comes next.

Write a short explanation of what makes this neuron fire. A good explanation is specific enough that \
someone holding only your explanation could look at a new marked token in new text and say whether \
the neuron fires there. Prefer a shared pattern (a grammatical role, a position in a construction, a \
concept) over a list of topics or words, when one pattern covers the examples. Say what the marked \
token is and what about the surrounding context matters. Neurons often fire on punctuation or \
function words as a place to summarise what came before, so check the context, not only the token.

Then choose one label:
- one_job: one pattern covers nearly all the examples, possibly with small related offshoots.
- two_related_jobs: two distinguishable patterns that are clearly related to each other.
- unrelated_mixture: two or more patterns with no sensible connection between them.
- unclear: you cannot find a pattern."""

TEST_SYSTEM = """You are testing whether an explanation of a neuron in a language model is accurate.

You will get an explanation of what makes the neuron fire, then a numbered list of text contexts. In \
each context exactly one token is wrapped in ⟦ ⟧. ⏎ is a newline. For each context, decide whether \
the neuron fires strongly on the marked token, judging only from the explanation. Some contexts are \
real firing sites and some are not; the mix is not necessarily even. Answer for every context."""

EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "explanation": {"type": "string"},
        "label": {"type": "string", "enum": LABELS},
    },
    "required": ["explanation", "label"],
    "additionalProperties": False,
}

TEST_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "fires": {"type": "boolean"}},
                "required": ["id", "fires"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}


class BudgetReached(Exception):
    pass


class Judge:
    """Thin wrapper around the Claude API that returns parsed JSON and tracks spending."""

    def __init__(self, model: str, budget: float):
        self.client = anthropic.Anthropic()
        self.model = model
        self.budget = budget
        self.spent = 0.0
        self.price_in, self.price_out = PRICES.get(model, PRICES["claude-opus-5-5"])

    def ask(self, system: str, user: str, schema: dict, effort: str) -> dict:
        if self.spent >= self.budget:
            raise BudgetReached(f"budget of ${self.budget:.2f} reached (spent ${self.spent:.2f})")
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            # If a safety classifier declines (web text can contain anything), retry on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        u = response.usage
        self.spent += (u.input_tokens * self.price_in + u.output_tokens * self.price_out) / 1e6
        if response.stop_reason == "refusal":
            raise ValueError("Claude declined this request")
        if response.stop_reason == "max_tokens":
            raise ValueError("response was cut off at max_tokens")
        return json.loads(next(b.text for b in response.content if b.type == "text"))


def train_contexts(tok, main_run, L, n, sign, show, before, after) -> tuple[list[str], float]:
    """The pole's top contexts from the main run (one per sequence) and its strongest activation."""
    T = main_run["meta"]["seq_len"]
    key = "pos" if sign > 0 else "neg"
    vals, idx = main_run[f"{key}_vals"][L, n].tolist(), main_run[f"{key}_idx"][L, n].tolist()
    lines, seen = [], set()
    for v, gi in zip(vals, idx):
        s, t = divmod(gi, T)
        if gi < 0 or s in seen:
            continue
        seen.add(s)
        lines.append(f"{v:+8.3f} | {render_context(tok, main_run['tokens'][s].tolist(), t, before, after)}")
        if len(lines) >= show:
            break
    return lines, abs(vals[0])


def build_test(held, i, sign, max_act, skip_first, n_each, rng) -> list[dict]:
    """Pick held-out tokens: n_each where the pole fires, n_each where it is quiet (half same-token)."""
    T = held["meta"]["seq_len"]
    a = (sign * held["acts"][i].float()).clone()  # [n_seqs, T]; large = fires on this pole
    a[:, :skip_first] = float("nan")  # never test positions the main run ignored
    flat, toks = a.reshape(-1), held["tokens"].reshape(-1)

    fire_idx = torch.nonzero(flat >= 0.30 * max_act).squeeze(1).tolist()
    quiet = flat <= 0.05 * max_act  # NaN compares False, so skipped positions drop out

    # Firing examples: at most one per sequence, so one repetitive document cannot fill the test.
    rng.shuffle(fire_idx)
    fires, seen = [], set()
    for gi in fire_idx:
        if gi // T not in seen:
            seen.add(gi // T)
            fires.append(gi)
        if len(fires) >= n_each:
            break

    fire_tokens = torch.tensor(sorted({int(toks[gi]) for gi in fires}), dtype=toks.dtype)
    same_pool = torch.nonzero(quiet & torch.isin(toks, fire_tokens)).squeeze(1).tolist()
    same = rng.sample(same_pool, min(len(same_pool), n_each // 2))
    rand_pool = torch.nonzero(quiet).squeeze(1)
    draws = [int(rand_pool[j]) for j in rng.sample(range(len(rand_pool)), min(len(rand_pool), 4 * n_each))]
    rand = [gi for gi in draws if gi not in set(same)][: n_each - len(same)]

    items = (
        [{"gi": gi, "kind": "fires"} for gi in fires]
        + [{"gi": gi, "kind": "quiet_same_token"} for gi in same]
        + [{"gi": gi, "kind": "quiet_random"} for gi in rand]
    )
    for it in items:
        it["act"] = round(float(flat[it["gi"]]) / max_act, 3)  # as a share of the pole's strongest activation
    rng.shuffle(items)
    return items, len(fire_idx)


def score(items: list[dict], answers: dict[int, bool]) -> dict:
    def rate(kinds, want):
        chosen = [it for it in items if it["kind"] in kinds]
        if not chosen:
            return None
        return sum(answers.get(it["id"], not want) == want for it in chosen) / len(chosen)

    caught = rate({"fires"}, True)
    rejected = rate({"quiet_same_token", "quiet_random"}, False)
    return {
        "balanced_accuracy": None if caught is None or rejected is None else round((caught + rejected) / 2, 3),
        "fires_caught": caught,
        "quiet_rejected": rejected,
        "quiet_random_rejected": rate({"quiet_random"}, False),
        "quiet_same_token_rejected": rate({"quiet_same_token"}, False),
    }


def write_table(rows: list[dict], path: Path, header: str):
    def pct(x):
        return "–" if x is None else f"{100 * x:.0f}%"

    out = [
        "# Autointerp results",
        "",
        header,
        "",
        "| Neuron | Pole | Label | Score | Fires caught | Random quiet rejected | Same-token quiet rejected | Explanation |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        s = r.get("score") or {}
        out.append(
            f"| L{r['layer']}/N{r['neuron']} | {r['pole']} | {r.get('label', r['status'])} | "
            f"{pct(s.get('balanced_accuracy'))} | {pct(s.get('fires_caught'))} | "
            f"{pct(s.get('quiet_random_rejected'))} | {pct(s.get('quiet_same_token_rejected'))} | "
            f"{r.get('explanation', '').replace('|', '/').replace(chr(10), ' ')} |"
        )
    scored = [r for r in rows if (r.get("score") or {}).get("balanced_accuracy") is not None]
    out += ["", f"{len(rows)} poles, {len(scored)} scored."]
    if scored:
        mean = sum(r["score"]["balanced_accuracy"] for r in scored) / len(scored)
        out.append(f"Mean score {100 * mean:.0f}% (guessing = 50%).")
        for lab in LABELS:
            k = sum(r.get("label") == lab for r in rows)
            out.append(f"- {lab}: {k} of {len(rows)}")
    path.write_text("\n".join(out) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B", help="the model whose neurons are being explained")
    p.add_argument("--judge", default="claude-opus-5-5", help="Claude model that explains and tests")
    p.add_argument("--results", default="results")
    p.add_argument("--heldout", default="", help="name of a different held-out set (heldout_<name>.pt)")
    p.add_argument("--neurons", nargs="*", help="subset of heldout.pt's neurons, as layer/neuron")
    p.add_argument("--show", type=int, default=20, help="top contexts shown when explaining")
    p.add_argument("--n-test", type=int, default=8, help="firing examples, and quiet examples, per test")
    p.add_argument("--min-fires", type=int, default=3, help="skip the test if held-out text has fewer firing sequences")
    p.add_argument("--before", type=int, default=24)
    p.add_argument("--after", type=int, default=4)
    p.add_argument("--budget", type=float, default=3.0, help="stop after spending this many USD")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="print the first pole's two prompts and exit; no API call")
    args = p.parse_args()

    run_dir = Path(args.results) / args.model.replace("/", "--")
    main_run = torch.load(run_dir / "acts.pt")
    stem = f"_{args.heldout}" if args.heldout else ""
    held = torch.load(run_dir / f"heldout{stem}.pt")
    tok = AutoTokenizer.from_pretrained(args.model)
    skip_first = main_run["meta"]["skip_first"]
    T = held["meta"]["seq_len"]

    wanted = {tuple(map(int, s.split("/"))) for s in args.neurons} if args.neurons else None
    def read_rows(path):
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    out_path = run_dir / f"autointerp{stem}.jsonl"
    rows = read_rows(out_path)
    done = {(r["layer"], r["neuron"], r["pole"]) for r in rows}
    # On a different dataset, reuse the explanations written from the main run instead of writing new ones.
    known = {
        (r["layer"], r["neuron"], r["pole"]): r
        for r in (read_rows(run_dir / "autointerp.jsonl") if args.heldout else [])
        if "explanation" in r
    }
    judge = None if args.dry_run else Judge(args.judge, args.budget)

    try:
        for i, (L, n) in enumerate(held["neurons"]):
            if wanted and (L, n) not in wanted:
                continue
            for pole, sign in (("+", 1), ("-", -1)):
                if (L, n, pole) in done:
                    continue
                rng = random.Random(f"{args.seed}/{L}/{n}/{pole}")
                lines, max_act = train_contexts(tok, main_run, L, n, sign, args.show, args.before, args.after)
                items, n_fire_tokens = build_test(held, i, sign, max_act, skip_first, args.n_test, rng)
                for k, it in enumerate(items, 1):
                    it["id"] = k
                    s, t = divmod(it["gi"], T)
                    it["text"] = render_context(tok, held["tokens"][s].tolist(), t, args.before, args.after)
                n_fires = sum(it["kind"] == "fires" for it in items)

                explain_user = (
                    f"Top contexts for the {'positive' if sign > 0 else 'negative'} pole of one neuron:\n\n"
                    + "\n".join(lines)
                )
                test_list = "\n".join(f"{it['id']}. {it['text']}" for it in items)

                if args.dry_run:
                    print(f"===== L{L}/N{n} {pole} pole: EXPLAIN prompt =====\n{EXPLAIN_SYSTEM}\n\n{explain_user}\n")
                    print(f"===== TEST prompt ({n_fires} firing, {len(items) - n_fires} quiet) =====")
                    print(f"{TEST_SYSTEM}\n\nExplanation: <from the first call>\n\nContexts:\n{test_list}\n")
                    print("answer key:", {it["id"]: (it["kind"], it["act"]) for it in items})
                    return

                row = {"layer": L, "neuron": n, "pole": pole, "max_act": round(max_act, 3), "judge": args.judge,
                       "heldout_firing_tokens": n_fire_tokens, "status": "ok"}
                try:
                    ex = known.get((L, n, pole)) or judge.ask(EXPLAIN_SYSTEM, explain_user, EXPLAIN_SCHEMA, effort="medium")
                    row.update(explanation=ex["explanation"], label=ex["label"])
                    if n_fires < args.min_fires:
                        row["status"] = "too_few_heldout_firings"
                    else:
                        ans = judge.ask(
                            TEST_SYSTEM,
                            f"Explanation: {ex['explanation']}\n\nContexts:\n{test_list}",
                            TEST_SCHEMA,
                            effort="low",
                        )
                        answers = {a["id"]: a["fires"] for a in ans["answers"]}
                        row["score"] = score(items, answers)
                        row["test"] = [
                            {"kind": it["kind"], "act": it["act"], "said_fires": answers.get(it["id"]), "text": it["text"]}
                            for it in items
                        ]
                except (ValueError, json.JSONDecodeError) as e:
                    row["status"] = f"error: {e}"
                rows.append(row)
                with out_path.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                acc = (row.get("score") or {}).get("balanced_accuracy")
                print(f"L{L}/N{n} {pole}  {row.get('label', row['status']):18} score={acc}  ${judge.spent:.2f}")
    except BudgetReached as e:
        print(e)
    except anthropic.AuthenticationError:
        raise SystemExit("No valid Anthropic credentials. Set ANTHROPIC_API_KEY and run again.")
    except anthropic.RateLimitError:
        print("Rate limited. Finished poles are saved; run the same command again to continue.")
    except anthropic.APIStatusError as e:
        print(f"API error {e.status_code}: {e.message}. Finished poles are saved; run again to continue.")
    except anthropic.APIConnectionError:
        print("Network error. Finished poles are saved; run again to continue.")
    except anthropic.AnthropicError as e:  # e.g. no credentials found at all
        raise SystemExit(f"{e}\nSet ANTHROPIC_API_KEY and run again.")

    header = (
        f"{args.model}, explained and tested by {args.judge}. Explanations come from the top {args.show} contexts "
        f"in {main_run['meta']['n_tokens']:,} tokens of {main_run['meta']['dataset']}; tests use "
        f"{held['meta']['n_tokens']:,} held-out tokens of {held['meta']['dataset']}. "
        "A token counts as firing at ≥30% of the pole's strongest activation and as quiet at ≤5%."
    )
    write_table(rows, run_dir / f"autointerp{stem}.md", header)
    if judge:
        print(f"spent about ${judge.spent:.2f}; wrote {run_dir / f'autointerp{stem}.md'}")


if __name__ == "__main__":
    main()
