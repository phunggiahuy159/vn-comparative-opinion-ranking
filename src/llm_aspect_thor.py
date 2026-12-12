"""Press aspect sentiment with three-hop chain-of-thought prompting (THOR, Fei et al. 2023), for the press source of EDR-MS.

The one-step prompt (src/llm_aspect_sentiment.py) reads many factual sentences as praise: spec lists, feature news and
descriptions of sample photos. These are the implicit / non-evaluative cases that THOR targets by splitting the decision:

  hop 1  target and aspect : is the sentence about the named phone itself, and which ranked aspects does it mention?
  hop 2  opinion or fact   : for each mentioned aspect, does the writer judge it, or only state facts? (quote the judging words)
  hop 3  polarity          : for each judged aspect, positive, negative or mixed?

Each hop is a new user turn in the same chat, conditioned on the model's earlier answers, as in THOR. A sentence stops at
the first hop that finds nothing, which keeps GPU time close to the one-step run. Zero-shot: the system prompt carries the
same aspect definitions and rules as the one-step prompt, without worked examples.

Input : data/expert_sentences.jsonl  (rows id, phone, sentence, source)
Output: results/llm_expert_aspects_thor.jsonl   rows {id, model, opinions, parse_ok, hop1, hop2}  (labels only, no text)
        results/llm_expert_thor_trace.jsonl     model reasoning per hop (quotes article text: git-ignored)
Runs on Kaggle GPU. Usage: python src/llm_aspect_thor.py [--model M --limit N]
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llm_extract import load_model

ROOT = Path(__file__).resolve().parent.parent
ASPECTS = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]

SYSTEM = """You read sentences from Vietnamese technology news articles. Each sentence is attributed to one smartphone, named in the input.
We want to know whether the WRITER EVALUATES that phone on four aspects:
- BATTERY: battery life, charging speed.
- CAMERA: photo / video quality, zoom, low-light results, camera features judged by their results.
- PERFORMANCE: speed, smoothness, gaming, heat, chip performance.
- SCREEN: display quality, brightness, colours, refresh rate, outdoor visibility.
You will answer in three steps. In each step, think in at most two short sentences, then give the JSON asked for on the last line."""

HOP1 = """Phone: {phone}
Sentence: {sentence}

Step 1 (target and aspect). Is this sentence about the phone {phone} itself, rather than another product, an accessory,
the brand in general, or market news? If it is, which of BATTERY, CAMERA, PERFORMANCE, SCREEN does it talk about?
Last line: {{"about_phone": true or false, "aspects": [...]}}"""

HOP2 = """Step 2 (opinion or fact). For each aspect you listed, does the writer JUDGE how good or bad it is, or only state facts?
Facts are: specifications or numbers alone, a list of features, prices, launch dates, rumours, leaks, software updates,
a description of what a sample photo shows, or what a person needs or plans. A marketing claim the writer states as fact
("chip mạnh giúp chơi game mượt") is a judgement. Quote the judging words if there are any.
Last line: {{"judged": {{"ASPECT": true or false, ...}}}}"""

HOP3 = """Step 3 (polarity). For each aspect the writer judges, is the judgement positive, negative, or mixed (both)?
Last line: {{"opinions": [{{"aspect": "...", "polarity": "positive|negative|mixed"}}]}}"""


def last_json(raw):
    """The last top-level JSON object in the model output, or None."""
    for m in reversed(list(re.finditer(r"\{(?:[^{}]|\{[^{}]*\})*\}", raw, re.S))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return None


def parse_hop1(raw):
    d = last_json(raw)
    if not isinstance(d, dict) or "about_phone" not in d:
        return None
    asp = [a for a in d.get("aspects", []) if a in ASPECTS] if d.get("about_phone") is True else []
    return sorted(set(asp))


def parse_hop2(raw, asked):
    d = last_json(raw)
    if not isinstance(d, dict) or not isinstance(d.get("judged"), dict):
        return None
    return sorted(a for a, v in d["judged"].items() if a in asked and v is True)


def parse_hop3(raw, asked):
    d = last_json(raw)
    if not isinstance(d, dict) or not isinstance(d.get("opinions"), list):
        return None
    out = []
    for o in d["opinions"]:
        if isinstance(o, dict) and o.get("aspect") in asked:
            pol = o.get("polarity")
            if pol == "mixed":
                out += [{"aspect": o["aspect"], "polarity": "positive"}, {"aspect": o["aspect"], "polarity": "negative"}]
            elif pol in ("positive", "negative"):
                out.append({"aspect": o["aspect"], "polarity": pol})
    return out


def generate(model, tok, chats, max_new):
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False) for c in chats]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def run_hop(model, tok, state, ids, make_turn, max_new, bs, name):
    """Append one user turn to each chat in ids, generate, and store the raw answer in state[i][name]."""
    ids = sorted(ids, key=lambda i: sum(len(m["content"]) for m in state[i]["chat"]))
    t0 = time.time()
    for b in range(0, len(ids), bs):
        idx = ids[b:b + bs]
        for i in idx:
            state[i]["chat"].append({"role": "user", "content": make_turn(state[i])})
        for i, raw in zip(idx, generate(model, tok, [state[i]["chat"] for i in idx], max_new)):
            state[i]["chat"].append({"role": "assistant", "content": raw})
            state[i][name] = raw
        print(f"{name} {b + len(idx)}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--load", choices=["auto", "4bit"], default="auto")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--max_new", type=int, default=140)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--input", default="data/expert_sentences.jsonl")
    ap.add_argument("--output", default="results/llm_expert_aspects_thor.jsonl")
    ap.add_argument("--trace", default="results/llm_expert_thor_trace.jsonl")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / args.input)]
    if args.limit:
        rows = rows[:args.limit]
    model, used = load_model(args.model, args.load)
    tok = AutoTokenizer.from_pretrained(used.split("|")[0], padding_side="left")
    model.eval()
    print("model:", used, "rows:", len(rows), flush=True)

    state = [{"row": r, "chat": [{"role": "system", "content": SYSTEM}]} for r in rows]
    # hop 1: target and aspect
    run_hop(model, tok, state, range(len(state)),
            lambda s: HOP1.format(phone=s["row"]["phone"], sentence=s["row"]["sentence"]), args.max_new, args.bs, "raw1")
    for s in state:
        s["hop1"] = parse_hop1(s["raw1"])
    # hop 2: opinion or fact, only for sentences about the phone with at least one aspect
    alive = [i for i, s in enumerate(state) if s["hop1"]]
    run_hop(model, tok, state, alive, lambda s: HOP2, args.max_new, args.bs, "raw2")
    for i in alive:
        state[i]["hop2"] = parse_hop2(state[i]["raw2"], state[i]["hop1"])
    # hop 3: polarity, only for judged aspects
    alive = [i for i in alive if state[i].get("hop2")]
    run_hop(model, tok, state, alive, lambda s: HOP3, args.max_new, args.bs, "raw3")
    for i in alive:
        state[i]["hop3"] = parse_hop3(state[i]["raw3"], state[i]["hop2"])

    out_p, tr_p = ROOT / args.output, ROOT / args.trace
    out_p.parent.mkdir(exist_ok=True)
    n_fail = 0
    with open(out_p, "w") as f, open(tr_p, "w") as g:
        for s in state:
            h1, h2, h3 = s["hop1"], s.get("hop2", []), s.get("hop3", [])
            ok = h1 is not None and (not h1 or h2 is not None) and (not h2 or h3 is not None)
            n_fail += not ok
            f.write(json.dumps({"id": s["row"]["id"], "model": used, "opinions": (h3 or []) if ok else [],
                                "parse_ok": ok, "hop1": h1, "hop2": h2}) + "\n")
            g.write(json.dumps({"id": s["row"]["id"], "raw1": s["raw1"], "raw2": s.get("raw2"), "raw3": s.get("raw3")},
                               ensure_ascii=False) + "\n")
    print(f"done {out_p}  parse_fail={n_fail}")


if __name__ == "__main__":
    main()
