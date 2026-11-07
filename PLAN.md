# 10-Day Interpretability Plan (Nov 7 → Nov 16, 2026)

**Goal:** go from zero to one small, honest, well-written interpretability project, and **submit the
Anthropic Residency application (Model Internals & Interpretability) on Nov 16**. The official deadline
is Nov 22, so Nov 17–22 is an emergency buffer only.

**Compute:** a local 4090 (24 GB) covers everything. The **$100** goes mostly to LLM API calls for
automated neuron explanations.

---

## The project: "Are a small LLM's neurons already clean?"

Run a small-scale, independent check of the essay's central empirical claim on models that fit on a 4090.

**Question:** in Qwen3-0.6B and Qwen3-1.7B (4B if time allows), what fraction of MLP neuron poles have
one main job? Does that fraction rise with model size, as the essay predicts ("bigger models learn
narrower neurons")?

**Why this is a good pick:** it's a direct test of a fresh, contested claim, it's cheap, and any outcome
is a result. It shows quick implementation, careful judgment and clear writing.

**Method:**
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
5. **Spot-check by hand.** Grade about 40 poles yourself. Report how often you agree with the LLM's labels.
6. **Run case studies.** Pick 2–3 neurons. Steer them, check both poles, and look for **recursive
   generalization**: a core job plus related offshoots.

**Budget check:** estimate the total tokens before running steps 3–4. Look up the current price of a
small, cheap Claude model, and set a hard spending cap in the script. Run 50 poles first and check
quality before scaling up.

**Cut from the earlier plan:** the SAE comparison and the 4B model by default. Both become "future work"
lines in the writeup.

---

## Schedule

### Nov 7–8: Foundations and setup
- [ ] Finish the Goodfire essay. List every claim you could test on a small model.
- [ ] Skim, at 30–45 minutes each: *Zoom In* (Distill, 2020); *Toy Models of Superposition* (intro and the
      first figures only); *Towards Monosemanticity* (intro only); *Language Models Can Explain Neurons
      in Language Models* (OpenAI, 2023).
- [ ] **Open the Greenhouse application** to see what it asks. Start drafting your background answers now.
- [ ] Set up the environment on the 4090: `torch`, `transformers`, `nnsight` or `transformer_lens`,
      `datasets`.

### Nov 9: First hands-on
- [ ] Load Qwen3-0.6B and hook the input to `down_proj`. For 20 random neurons, print the top-activating
      contexts and **read them yourself**. Write a one-line guess for each.
- [ ] Browse Neuronpedia (neuronpedia.org) for 15 minutes to see what dashboards look like.
- **Checkpoint:** you can explain in your own words what a neuron, a pole, superposition and an SAE are.

### Nov 10–12: Build and run the audit
- [ ] Nov 10: streaming top-k / bottom-k collector (step 2), tested on 0.6B with 1M tokens, then the full
      run on 0.6B and 1.7B.
- [ ] Nov 11: autointerp and scoring scripts (steps 3–4) with a budget cap. Trial on 50 poles.
- [ ] Nov 12: full autointerp run on both sizes. Start 4B only if everything else is done.
- **Checkpoint (Nov 12 evening):** a results table with the share labeled one job / two related jobs /
      unclear, by model size and depth.

### Nov 13–14: Analysis
- [ ] Nov 13: hand-grade about 40 poles (step 5). Make 2 plots: interpretability by depth and size, and
      score distributions.
- [ ] Nov 14: 2–3 neuron case studies with steering and both poles (step 6). Write down honest limitations:
      small models, the scorer's biases, sensitivity to the threshold choice.

### Nov 15: Writeup
- [ ] A blog post or GitHub README of 1,200–2,000 words: the question, the method, the results, the case
      studies, what surprised you, the limitations, and what you'd do next.
- [ ] Clean the repo so someone else can reproduce a result with one command.

### Nov 16: Apply
- [ ] Finish the application answers. Lead with the technical work you've led before (what the
      residency weighs most), and use this project as evidence that you can move fast in interpretability.
- [ ] **Submit.**

---

## Rules of thumb
- **Look at data before automating.** Read raw top-activating examples yourself before trusting any LLM label.
- **Cut scope, not quality.** If behind, cut in this order: 1.7B (keep 0.6B only), then case studies down
  to 1, then plots down to 1. Never skip the hand-grading or the limitations section.
- **Don't let the project eat the application.** If Nov 15 arrives and the results are thin, write up what
  you have honestly. A clear partial result beats a late, polished one.
- **Ask questions as you go.** Bring me confusing papers, code errors or weird neurons.
