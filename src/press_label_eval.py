"""Evaluate press aspect-sentiment labellers (one-step few-shot, one-step zero-shot, three-hop THOR) on a hand-labelled sample.

  sample : draw a stratified sample from data/expert_sentences.jsonl (half the sentences the one-step labeller marked as
           opinions, half it left empty), write data/press_eval_review.csv (text, git-ignored) for labelling and
           results/press_eval_sample.json (ids and strata only). The sheet shows no model labels, so labelling is blind.
  score  : read the gold column (team_gold where filled, else claude_gold) and score each labels file.

Gold format: "CAMERA+;BATTERY-" (aspect plus polarity, + or -; a mixed judgement is "CAMERA+;CAMERA-"), or "none".
A sentence counts as an opinion only if the writer evaluates the NAMED phone (the one the sentence is attributed to);
an opinion about another phone is "none", so linking errors count as errors.

Scores are on (sentence, aspect, polarity) triples, with inverse-probability weights per stratum so that precision and
recall estimate the full population of 2,942 sentences; 95% intervals by stratified bootstrap over sentences.
Usage: python src/press_label_eval.py sample | score
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "data" / "press_eval_review.csv"
SAMPLE = ROOT / "results" / "press_eval_sample.json"
SYSTEMS = {"one-step few-shot": "results/llm_expert_aspects.jsonl",
           "one-step zero-shot": "results/llm_expert_aspects_0shot.jsonl",
           "three-hop (THOR)": "results/llm_expert_aspects_thor.jsonl"}


def load_labels(path):
    out = {}
    for line in open(ROOT / path):
        r = json.loads(line)
        out[r["id"]] = {(o["aspect"], "+" if o["polarity"] == "positive" else "-") for o in r["opinions"]} if r.get("parse_ok") else set()
    return out


def parse_gold(s):
    s = (s or "").strip()
    if not s:
        return None
    if s.lower() == "none":
        return set()
    return {(t.strip()[:-1].upper(), t.strip()[-1]) for t in s.split(";") if t.strip()}


def sample(n_per, seed):
    rows = [json.loads(l) for l in open(ROOT / "data" / "expert_sentences.jsonl")]
    base = load_labels(SYSTEMS["one-step few-shot"])
    strata = {"opinion": [r for r in rows if base.get(r["id"])], "empty": [r for r in rows if not base.get(r["id"])]}
    rng = random.Random(seed)
    picked = []
    for name, pool in strata.items():
        picked += [(name, r) for r in rng.sample(pool, n_per)]
    rng.shuffle(picked)  # the sheet order hides the stratum
    if SHEET.exists():
        raise SystemExit(f"{SHEET} exists; delete it first to draw a new sample")
    with open(SHEET, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["i", "id", "phone", "sentence", "claude_gold", "team_gold", "team_note"])
        for i, (_, r) in enumerate(picked):
            w.writerow([i, r["id"], r["phone"], r["sentence"], "", "", ""])
    SAMPLE.write_text(json.dumps({"seed": seed, "n_per_stratum": n_per,
                                  "stratum_sizes": {k: len(v) for k, v in strata.items()},
                                  "rows": [{"id": r["id"], "stratum": s} for s, r in picked]}, indent=1))
    print(f"wrote {SHEET} ({len(picked)} rows) and {SAMPLE}")


def prf(ids, gold, pred, w):
    tp = sum(w[i] * len(gold[i] & pred.get(i, set())) for i in ids)
    fp = sum(w[i] * len(pred.get(i, set()) - gold[i]) for i in ids)
    fn = sum(w[i] * len(gold[i] - pred.get(i, set())) for i in ids)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def score(n_boot, seed, gold_from="auto", allow_missing=False):
    """gold_from: 'team' (team_gold only), 'claude' (claude_gold only, provisional) or 'auto' (team when every row has a team
    label, else claude). The two are never mixed in one score."""
    meta = json.loads(SAMPLE.read_text())
    stratum = {r["id"]: r["stratum"] for r in meta["rows"]}
    if not SHEET.exists():
        raise SystemExit(f"{SHEET.relative_to(ROOT)} not found (git-ignored: it quotes article text); run `sample` first")
    rows = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
    team_done = sum(parse_gold(r["team_gold"]) is not None for r in rows)
    col = {"auto": "team_gold" if team_done == len(rows) else "claude_gold", "team": "team_gold", "claude": "claude_gold"}[gold_from]
    gold = {r["id"]: parse_gold(r[col]) for r in rows if parse_gold(r[col]) is not None}
    ids = [i for i in stratum if i in gold]
    missing_sys = [n for n, p in SYSTEMS.items() if not (ROOT / p).exists()]
    if missing_sys and not allow_missing:
        raise SystemExit(f"system outputs missing: {missing_sys} (use --allow_missing to score the others)")
    w = {i: meta["stratum_sizes"][stratum[i]] / meta["n_per_stratum"] for i in ids}
    rng = np.random.default_rng(seed)
    by_s = {s: [i for i in ids if stratum[i] == s] for s in meta["stratum_sizes"]}
    res = {"n_labelled": len(ids), "gold_column": col, "provisional": col != "team_gold", "team_labels_done": team_done,
           "strata_complete": {s: sum(1 for i in ids if stratum[i] == s) == meta["n_per_stratum"] for s in meta["stratum_sizes"]},
           "gold_opinion_sentences": sum(1 for i in ids if gold[i]), "systems": {}}
    preds = {name: load_labels(p) for name, p in SYSTEMS.items() if (ROOT / p).exists()}
    boots = []
    for _ in range(n_boot):
        bs = [x for s in by_s.values() for x in rng.choice(s, len(s), replace=True)] if ids else []
        boots.append(bs)
    for name, pred in preds.items():
        p, r, f = prf(ids, gold, pred, w)
        fb = [prf(b, gold, pred, w) for b in boots]
        # sentence level: does the system say "opinion" exactly when the gold does (any aspect)?
        acc_op = float(np.mean([bool(pred.get(i)) == bool(gold[i]) for i in by_s["opinion"]]))
        acc_em = float(np.mean([bool(pred.get(i)) == bool(gold[i]) for i in by_s["empty"]]))
        res["systems"][name] = {"precision": p, "recall": r, "f1": f,
                                "f1_ci": [float(np.percentile([x[2] for x in fb], q)) for q in (2.5, 97.5)],
                                "precision_ci": [float(np.percentile([x[0] for x in fb], q)) for q in (2.5, 97.5)],
                                "opinion_decision_acc_stratum_opinion": acc_op,
                                "opinion_decision_acc_stratum_empty": acc_em,
                                "n_triples_predicted_sample": sum(len(pred.get(i, set())) for i in ids)}
    names = list(preds)
    if "three-hop (THOR)" in preds and "one-step few-shot" in preds:
        a, b = preds["three-hop (THOR)"], preds["one-step few-shot"]
        d = [prf(x, gold, a, w)[2] - prf(x, gold, b, w)[2] for x in boots]
        res["thor_minus_fewshot_f1"] = {"diff": prf(ids, gold, a, w)[2] - prf(ids, gold, b, w)[2],
                                        "ci": [float(np.percentile(d, q)) for q in (2.5, 97.5)]}
    out = ROOT / "results" / "press_label_eval.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--n_per", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--gold", choices=["auto", "team", "claude"], default="auto")
    ap.add_argument("--allow_missing", action="store_true")
    args = ap.parse_args()
    sample(args.n_per, args.seed) if args.cmd == "sample" else score(args.n_boot, args.seed, args.gold, args.allow_missing)


if __name__ == "__main__":
    main()
