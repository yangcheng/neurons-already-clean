"""Run interp.collect on a Modal cloud GPU, unchanged.

Results go to the Modal volume `interp-results`, laid out exactly like the local `results/` folder,
so you can download them and run `interp.report` on your Mac.

Usage (Modal CLI via uvx; no install needed):
    # smoke test: 200K tokens on Qwen3-0.6B
    uvx modal run modal_app.py --args "--model Qwen/Qwen3-0.6B --n-tokens 200000"

    # full run, detached so it keeps going if your laptop sleeps
    uvx modal run --detach modal_app.py --args "--model Qwen/Qwen3-1.7B --n-tokens 5000000 --batch-size 128"

    # bigger GPU for one run
    uvx modal run modal_app.py --gpu A100 --args "..."

    # held-out activations for a few neurons (interp.heldout), after the main run of that model
    uvx modal run modal_app.py --gpu A100-80GB --script heldout --args "--model Qwen/Qwen3-32B --batch-size 16"

    # ablation story for a big model: pick specific neurons, mute them, show before/after text (interp.story)
    uvx modal run modal_app.py --gpu A100-80GB --script story --args "--model Qwen/Qwen3-32B --batch-size 16"

    # ablation of the random-sample neurons in heldout.pt (interp.ablate), after --script heldout
    uvx modal run modal_app.py --gpu A100-80GB --script ablate --args "--model Qwen/Qwen3-32B --batch-size 16"

    # download results, then read neurons locally
    uvx modal volume get interp-results Qwen--Qwen3-0.6B results/
    uv run python -m interp.report --model Qwen/Qwen3-0.6B --n 20

Everything in --args is passed straight to interp.collect, or to interp.heldout with --script heldout.
"""

import os
import shlex

import modal

app = modal.App("interp")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch>=2.5", "transformers>=5.8", "datasets>=3.0", "tqdm")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_python_source("interp")
)

results = modal.Volume.from_name("interp-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("interp-hf-cache", create_if_missing=True)  # model weights, reused across runs

# Forward your local HF_TOKEN to the container (higher Hub rate limits, gated models). Skipped if unset.
hf_secrets = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []


@app.function(
    image=image,
    gpu="L4",  # 24 GB and cheap
    volumes={"/results": results, "/cache": hf_cache},
    secrets=hf_secrets,
    timeout=6 * 60 * 60,
)
def collect(argv: list[str], script: str = "collect"):
    import importlib
    import sys

    # collect.py takes --out, heldout.py and control.py take --results; both mean the results folder.
    out_flag = "--out" if script == "collect" else "--results"
    results.reload()  # see files written by earlier runs
    sys.argv = [f"interp.{script}", *argv, out_flag, "/results"]
    try:
        importlib.import_module(f"interp.{script}").main()
    finally:
        results.commit()
        hf_cache.commit()


@app.local_entrypoint()
def main(args: str = "", gpu: str = "L4", script: str = "collect"):
    if script not in ("collect", "heldout", "control", "story", "ablate"):
        raise SystemExit("--script must be collect, heldout, control, story or ablate")
    argv = shlex.split(args)
    if "--out" in argv or "--results" in argv:
        raise SystemExit("the results folder is set by modal_app.py (the interp-results volume)")
    # Bigger GPUs are for big models, whose weights pass through CPU RAM on the way to the GPU
    # (Qwen3-32B is about 66 GB), so reserve 96 GB of RAM too.
    fn = collect if gpu == "L4" else collect.with_options(gpu=gpu, memory=96 * 1024)
    fn.remote(argv, script)
