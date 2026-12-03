"""Run interp.collect_moe (neuron collection for Inkling 2 Mini, a mixture-of-experts model) on a Modal GPU.

Separate from modal_app.py because this model needs a newer transformers (>= 5.24, the first release with
the `inkling2_loop` architecture) and a different collector. Results go to the same `interp-results` volume.

Usage:
    # print how the model is built (module tree, weight dtypes, memory); no collection
    uvx modal run modal_inkling.py --args "--inspect"

    # smoke test: 100K tokens
    uvx modal run modal_inkling.py --args "--n-tokens 100000 --batch-size 128"

    # download, then read neurons locally
    uvx modal volume get interp-results thinkingmachines--Inkling-2-Mini results/
    uv run python -m interp.report --model thinkingmachines/Inkling-2-Mini --n 20

Everything in --args is passed straight to interp.collect_moe (see its --help).
"""

import os
import shlex

import modal

app = modal.App("interp-inkling")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch>=2.9", "transformers>=5.24.1", "accelerate", "datasets>=3.0", "tqdm")
    .env({"HF_HOME": "/cache/hf"})
    .add_local_python_source("interp")
)

results = modal.Volume.from_name("interp-results", create_if_missing=True)
hf_cache = modal.Volume.from_name("interp-hf-cache", create_if_missing=True)  # model weights, reused across runs

# Forward your local HF_TOKEN to the container (higher Hub rate limits). Skipped if unset.
hf_secrets = [modal.Secret.from_local_environ(["HF_TOKEN"])] if os.environ.get("HF_TOKEN") else []


@app.function(
    image=image,
    gpu="A100-80GB",
    memory=96 * 1024,  # the weights pass through CPU RAM on the way to the GPU
    volumes={"/results": results, "/cache": hf_cache},
    secrets=hf_secrets,
    timeout=6 * 60 * 60,
)
def collect(argv: list[str]):
    import sys

    from interp import collect_moe as c

    sys.argv = ["interp.collect_moe", *argv, "--out", "/results"]
    try:
        c.main()
    finally:
        results.commit()
        hf_cache.commit()


@app.local_entrypoint()
def main(args: str = "", gpu: str = "A100-80GB"):
    argv = shlex.split(args)
    if "--out" in argv:
        raise SystemExit("--out is set by modal_inkling.py (results go to the interp-results volume)")
    fn = collect if gpu == "A100-80GB" else collect.with_options(gpu=gpu)
    fn.remote(argv)
