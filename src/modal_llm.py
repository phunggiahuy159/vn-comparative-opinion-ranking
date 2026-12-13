"""Run the LLM pairwise-judge prompts (src/llm_pairwise.py build) on Modal: vLLM, Qwen2.5-14B-Instruct, one H100, greedy.

  MODAL_PROFILE=<profile> .venv/bin/modal run src/modal_llm.py [--prompts data/llm_pairwise_prompts.jsonl] [--out results/llm_pairwise_raw.jsonl]
"""
import json
from pathlib import Path

import modal

MODEL = "Qwen/Qwen2.5-14B-Instruct"
app = modal.App("vn-opinion-llm-pairwise")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("vllm==0.9.1", "transformers==4.53.2", "huggingface_hub[hf_transfer]")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}))
hf_cache = modal.Volume.from_name("hf-cache-vn-opinion", create_if_missing=True)


@app.function(image=image, gpu="H100", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def generate(batches):
    """batches: list of (max_tokens, [{"id", "messages"}]); returns [{"id", "output"}]."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.92, seed=0)
    out = []
    for max_tokens, rows in batches:
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        res = llm.chat([r["messages"] for r in rows], sp, use_tqdm=False)
        out += [{"id": r["id"], "output": o.outputs[0].text, "model": MODEL} for r, o in zip(rows, res)]
        print(f"done {len(rows)} prompts (max_tokens={max_tokens})", flush=True)
    hf_cache.commit()
    return out


@app.local_entrypoint()
def main(prompts: str = "data/llm_pairwise_prompts.jsonl", out: str = "results/llm_pairwise_raw.jsonl"):
    root = Path(__file__).resolve().parent.parent
    rows = [json.loads(l) for l in open(root / prompts)]
    short = [r for r in rows if r["variant"] in ("zero", "few")]
    long_ = [r for r in rows if r["variant"] not in ("zero", "few")]
    res = generate.remote([(24, short), (600, long_)])
    with open(root / out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
    print(f"wrote {out}: {len(res)} outputs")
