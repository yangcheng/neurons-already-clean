# 10-Day Interpretability Plan (Nov 7 → Nov 16, 2026)

**Goal:** go from zero to one small, honest, well-written interpretability project, and **submit the
Anthropic Residency application (Model Internals & Interpretability) on Nov 16**. The official deadline
is Nov 22, so Nov 17–22 is an emergency buffer only.

**Compute (updated Nov 30):** the 4090 is dropped. Work is split between the M4 MacBook Air (32 GB) and
Modal (`modal_app.py`).

- **Mac:** developing and debugging hooks and the collector on Qwen3-0.6B with small runs (≤200K tokens,
  about 2 minutes), `interp.report`, reading neurons by hand, the autointerp and scoring scripts (LLM API
  calls, no GPU), hand-grading, plots, single-neuron steering checks on 0.6B, and the writeup.
- **Modal:** the full collection runs (5M tokens): 0.6B on an L4, and Qwen3-32B on an A100-80GB or H100
  (about 64 GB in half precision). Smoke-tested Nov 30 on an A100-80GB: 100K tokens at batch 16 ran at
  about 1,300 tokens/s, so the 5M-token run is roughly 65 minutes of forward passes.

Only two models are used: **0.6B** (fast, runs anywhere, for building and checking the pipeline) and
**32B** (the model the essay's numbers are about). The sizes in between are dropped.

Measured on the Mac (MPS, batch 32): 0.6B runs at about 1,500 tokens/s, so a 5M-token run would take
about an hour and the fanless Air may slow down as it heats.

The **$100** goes mostly to LLM API calls for automated neuron explanations; Modal has about $60 of
credit.

---

## The project: "Are a small LLM's neurons already clean?"

Run a small-scale, independent check of the essay's central empirical claim. The essay releases no code
or weights and gives no exact protocol, so this replicates the claim, not the pipeline.

**Question:** in Qwen3-32B, what fraction of MLP neuron poles have one main job? The essay reports
roughly 90% with one main job, about 7% with two related jobs, and 2–4% not understood. Does an
independent check with a pre-registered protocol agree?

**Second question:** is that fraction lower in Qwen3-0.6B, as the essay predicts ("bigger models learn
narrower neurons")? Two sizes give a comparison, not a trend, and the writeup should say so.

**Order:** build and validate the whole pipeline on 0.6B first (collection, autointerp, scoring, random-
direction control). Run 32B only once that works end to end, so the expensive run happens once.

**Why this is a good pick:** it's a direct test of a fresh, contested claim, it's cheap, and any outcome
is a result. It shows quick implementation, careful judgment and clear writing.

**Method:**
0. **Pre-register.** Before the full analysis, commit `PREREG.md`: how neurons are sampled (random), the
   score threshold for "one job", the controls, and what result would count *against* the essay. The git
   history proves the rules came first.
1. **Define a neuron.** In Qwen3's SwiGLU MLP, a neuron is one element of `silu(gate(x)) * up(x)`, which is
   the input to `down_proj`. It can be positive *or* negative, so each neuron has two **poles** you analyze
   separately.
2. **Collect activations.** Stream about 5M tokens (e.g. a FineWeb-Edu sample). For about 150 random
   neurons per depth group (early, middle, late), keep only the top-k and bottom-k contexts. Use a
   streaming heap so you never store full activation tensors.
3. **Explain each pole (autointerp).** Show an LLM the top contexts with the activating tokens marked, and
   ask for a short explanation plus a label: *one job / two related jobs / unclear*.
4. **Score each explanation.** Give the LLM held-out contexts (some real activators, some random) and check
   whether the explanation predicts which ones activate. This is detection scoring, as in EleutherAI's
   `delphi`.
4b. **Control: random directions.** Run steps 2–4 unchanged on random unit-norm mixtures of the same
   layer's neurons (same count per depth group). Report real-neuron scores *against* this baseline. If
   they're about equal, the scorer is too lenient and "% clean" means nothing. Also report how "% clean"
   moves as the threshold changes.
5. **Spot-check by hand.** Grade about 40 poles yourself. Report how often you agree with the LLM's labels.
6. **Run case studies.** Pick 2–3 neurons. Steer them, check both poles, and look for **recursive
   generalization**: a core job plus related offshoots.

**Budget check:** estimate the total tokens before running steps 3–4. Look up the current price of a
small, cheap Claude model, and set a hard spending cap in the script. Run 50 poles first and check
quality before scaling up.

**Cut from the earlier plan:** the SAE comparison and the intermediate sizes (1.7B, 4B, 8B). Both become
"future work" lines in the writeup.

---

## Schedule

> **Revised Nov 8.** Added a light ARENA block (Nov 8–9) to learn hooks properly. To make room: the
> collector (`interp/collect.py`) is already written, so Nov 10 becomes "test and run" instead of
> "build"; the paper skims are trimmed, since the essay walkthrough already covered the history.
> Every later date is unchanged.

### Nov 7: Essay (done)
- [x] Read the Goodfire essay's Short Version, with Q&A on the basic terms (neurons, firing, poles,
      superposition vs. recursive generalization).
- [x] Check the essay's claims against its sources (slide deck: "Already Clean, Explained").
- [x] Write `interp/collect.py` and `interp/report.py`. They're committed, but there are no results in
      this checkout yet; check the 4090 machine for a `results/` folder before re-running.

### Nov 8: Setup and ARENA, part 1
- [ ] **Open the Greenhouse application** to see what it asks. Start a rough draft of your background
      answers (30 minutes; you'll polish them Nov 16).
- [ ] Set up the environment on the Mac (`uv sync`), and check that Qwen3-0.6B loads.
- [ ] **ARENA 1.1** at learn.arena.education (Chapter 1, TransformerLens intro): run models, cache
      activations, and the **hooks** exercises. Type the code yourself. About 3–4 hours.

### Nov 9: ARENA, part 2, and first hands-on
- [ ] Morning: finish the ARENA 1.1 hooks exercises. **Stop there.** ARENA 1.2 and later wait until
      after you submit.
- [ ] Afternoon: run `collect.py` on Qwen3-0.6B with a small sample (about 200K tokens). For 20 random
      neurons, read the top contexts **yourself** and write a one-line guess for each, both poles.
- [ ] Browse Neuronpedia (neuronpedia.org) for 15 minutes to compare dashboards.
- **Checkpoint:** you can explain in your own words what a neuron, a pole, a hook, superposition and an
      SAE are, and why a neuron's value at a token depends on everything before it.

### Nov 10: Full collection run, and reading
- [ ] Test `collect.py` on 0.6B with 200K tokens on the Mac and check the output. Then run the full 5M
      tokens on 0.6B on Modal (`--detach`). The 32B run waits until the pipeline works on 0.6B.
- [ ] While it runs: skim *Language Models Can Explain Neurons* (OpenAI, 2023), especially its
      explain-then-simulate scoring, which your step 4 improves on. Skim *Towards Monosemanticity*
      (intro only). Skip *Zoom In* and *Toy Models* beyond what the slide deck covers.

### Nov 11–12: Autointerp
- [ ] Nov 11: autointerp and scoring scripts (steps 3–4) with a budget cap. Trial on 50 poles and
      read the results.
- [ ] Nov 12: full autointerp run on 0.6B. Then the 32B collection run on Modal and its autointerp run.
- **Checkpoint (Nov 12 evening):** a results table with the share labeled one job / two related jobs /
      unclear, by model size and depth.

### Nov 13–14: Analysis
- [ ] Nov 13: hand-grade about 40 poles (step 5). Make 2 plots: interpretability by depth and size, and
      score distributions.
- [ ] Nov 14: 2–3 neuron case studies with steering, both poles, and **minimal-pair tests** (change one
      word, check the neuron responds as the explanation predicts) (step 6). Write down honest
      limitations: small models, the scorer's biases, sensitivity to the threshold choice.

### Nov 15: Writeup
- [ ] A blog post or GitHub README of 1,200–2,000 words: the question, the method, the results, the case
      studies, what surprised you, the limitations, and what you'd do next.
- [ ] Clean the repo so someone else can reproduce a result with one command.

### Nov 16: Apply
- [ ] Finish the application answers. Lead with the technical work you've led before (what the
      residency weighs most), and use this project as evidence that you can move fast in interpretability.
- [ ] **Submit.**
- [ ] Then the ARENA application: drafts are in [applications/arena.md](applications/arena.md). Add the
      writeup link to the first answer, check the cohort dates, and submit.

---

## Rules of thumb
- **Look at data before automating.** Read raw top-activating examples yourself before trusting any LLM label.
- **Cut scope, not quality.** If behind, cut in this order: ARENA beyond the hooks exercises, then case studies down to 1, then plots down to 1. Never skip the hand-grading or
  the limitations section.
- **Don't let the project eat the application.** If Nov 15 arrives and the results are thin, write up what
  you have honestly. A clear partial result beats a late, polished one.
- **After submitting:** ARENA 1.2 onward (induction heads, SAEs) is good follow-up study.
- **Ask questions as you go.** Bring me confusing papers, code errors or weird neurons.
