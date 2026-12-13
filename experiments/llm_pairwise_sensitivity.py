"""Diagnostics for the LLM pairwise judge, added after the pre-registered analysis (not pre-registered):
(1) agreement of each verdict with the spec-proxy order of the two phones, against a coin and against press sentiment
    (the phone with the higher positive share of press mentions); (2) EDR with the three-hop comparisons at fixed
    error rates ε instead of the Dawid-Skene value, whose six 'annotators' share one model and so share their errors.
Output: results/llm_pairwise_sensitivity.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
import spec_proxies as SP  # noqa: E402
from baselines import build_matrix, sentiment_prior  # noqa: E402
from edr import edr_bma_per_aspect  # noqa: E402
from press_ablation import comp_sets  # noqa: E402
from real_rank import ASPECTS, dump, load, overall  # noqa: E402


def main(B=2000):
    allp, prods, senti, comps, groups = load(10)
    keys = list(prods)
    base = comp_sets(prods, comps)
    T = SP.targets(SP.load(allp), SP.chip_scores())
    fitkw = dict(price={k: v["price"] for k, v in prods.items() if v.get("price")}, brand={k: prods[k]["brand"] for k in keys},
                 groups={b: [k for k in ks if k in prods] for b, ks in groups.items()})
    expert = {}
    for k, v in json.loads((ROOT / "data" / "expert_senti.json").read_text()).items():
        p_, a_ = k.split("|")
        expert[(p_, a_)] = v
    share = lambda p, a: ((expert.get((p, a)) or {}).get("pos", 0) + 1) / ((expert.get((p, a)) or {}).get("pos", 0) + (expert.get((p, a)) or {}).get("neg", 0) + 2)
    out = {"agreement_with_proxy": {}, "fixed_eps": {}}
    for v in ("zero", "few", "cot", "named"):
        lc = [json.loads(l) for l in open(ROOT / "results" / f"llm_pairwise_comps_{v}.jsonl")]
        ok = [(c, T[c["aspect"]]) for c in lc if c["winner"] in T[c["aspect"]] and c["loser"] in T[c["aspect"]]
              and T[c["aspect"]][c["winner"]] != T[c["aspect"]][c["loser"]]]
        agree = [t[c["winner"]] > t[c["loser"]] for c, t in ok]
        press = [share(c["winner"], c["aspect"]) > share(c["loser"], c["aspect"]) for c, _ in ok]
        out["agreement_with_proxy"][v] = {"n": len(ok), "llm_winner_has_higher_proxy": round(float(np.mean(agree)), 3) if ok else None,
                                          "llm_winner_has_higher_press_positive_share": round(float(np.mean(press)), 3) if ok else None}
    sent = {}
    for a in ASPECTS:
        nodes, _ = build_matrix([], a, keys)
        sent[a] = dict(zip(nodes, sentiment_prior(nodes, a, senti)))
    m0 = edr_bma_per_aspect(keys, ASPECTS, base, senti, **fitkw)
    lc = [json.loads(l) for l in open(ROOT / "results" / "llm_pairwise_comps_cot.jsonl")]
    for e in (0.1, 0.2, 0.3, 0.4):
        full = base + [dict(c, eps=e) for c in lc]
        m = edr_bma_per_aspect(keys, ASPECTS, full, senti, **fitkw)
        o = overall({a: {"sentiment": sent[a], "without": m0.quality(a), "with": m.quality(a)} for a in ASPECTS}, T, keys, B=B, ref="without")
        out["fixed_eps"][str(e)] = {"with": o["with"]["mean_spearman"], "diff": o["with"]["diff_vs_without"], "ci95": o["with"]["ci95"]}
        print(e, out["fixed_eps"][str(e)], flush=True)
    print(json.dumps(out["agreement_with_proxy"], indent=1))
    dump(ROOT / "results" / "llm_pairwise_sensitivity.json", out, indent=2)


if __name__ == "__main__":
    main()
