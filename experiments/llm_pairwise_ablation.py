"""What the LLM pairwise judge (src/llm_pairwise.py) adds to EDR on real data: the pre-registered analysis in STATUS.md.

Primary: EDR with γ averaged per aspect by Laplace evidence, current comparisons (buyer + press) vs the same plus the
three-hop ("cot") LLM comparisons; same phones, sentiment, proxies and bootstrap draws; paired 95% CI of the difference.
Secondary: the other prompt variants (zero-shot, few-shot, named = leakage check); the main γ rule (held-out choice when
≥ 15 comparisons are usable, folds by phone pair) with the LLM comparisons; LLM-only rankers: Bradley-Terry on the
pairwise verdicts and the pointwise 1-5 score, against press sentiment on the same evidence.

Output: results/llm_pairwise_ablation.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import spec_proxies as SP  # noqa: E402
from baselines import bradley_terry, build_matrix, sentiment_prior  # noqa: E402
from edr import edr_bma_per_aspect, edr_joint_bma, select_gamma, usable_comparisons  # noqa: E402
from press_ablation import comp_sets  # noqa: E402
from real_rank import ASPECTS, MIN_USABLE, dump, load, overall  # noqa: E402

VARIANTS = ["cot", "zero", "few", "named"]


def llm_comps(v):
    p = ROOT / "results" / f"llm_pairwise_comps_{v}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main(B=2000):
    allp, prods, senti, comps, groups = load(10)
    keys = list(prods)
    base = comp_sets(prods, comps)
    T = SP.targets(SP.load(allp), SP.chip_scores())
    fitkw = dict(price={k: v["price"] for k, v in prods.items() if v.get("price")}, brand={k: prods[k]["brand"] for k in keys},
                 groups={b: [k for k in ks if k in prods] for b, ks in groups.items()})
    sent = {}
    for a in ASPECTS:
        nodes, _ = build_matrix([], a, keys)
        sent[a] = dict(zip(nodes, sentiment_prior(nodes, a, senti)))
    expert = {}
    for k, v in json.loads((ROOT / "data" / "expert_senti.json").read_text()).items():
        p_, a_ = k.split("|")
        if p_ in prods:
            expert[(p_, a_)] = {"pos": v["pos"], "neg": v["neg"]}
    out = {"phones": len(keys), "base_comparisons": len(base), "rows": {}}
    m_base = edr_bma_per_aspect(keys, ASPECTS, base, senti, **fitkw)
    j_base = edr_joint_bma(keys, ASPECTS, base, senti, **fitkw)
    for v in VARIANTS:
        lc = llm_comps(v)
        if not lc:
            continue
        full = base + [c for c in lc if c["winner"] in prods and c["loser"] in prods]
        m_full = edr_bma_per_aspect(keys, ASPECTS, full, senti, **fitkw)
        scores = {a: {"sentiment": sent[a], "without": m_base.quality(a), "with": m_full.quality(a)} for a in ASPECTS}
        o = overall(scores, T, keys, B=B, ref="without")
        row = {"comparisons": len(lc), "usable_for_gamma": len(usable_comparisons(full, keys, ASPECTS)),
               "without": o["without"]["mean_spearman"], "with": o["with"]["mean_spearman"],
               "diff": o["with"]["diff_vs_without"], "ci95": o["with"]["ci95"],
               "gamma_mean_with": m_full.gamma_mean()}
        if v == "cot":
            j_full = edr_joint_bma(keys, ASPECTS, full, senti, **fitkw)
            sj = {a: {"sentiment": sent[a], "without": j_base.quality(a), "with": j_full.quality(a)} for a in ASPECTS}
            oj = overall(sj, T, keys, B=B, ref="without")
            row["joint_one_gamma"] = {"without": oj["without"]["mean_spearman"], "with": oj["with"]["mean_spearman"],
                                      "diff": oj["with"]["diff_vs_without"], "ci95": oj["with"]["ci95"],
                                      "gamma_mean_with": round(j_full.gamma_mean(), 3)}
            if row["usable_for_gamma"] >= MIN_USABLE:   # the main rule: γ chosen on held-out comparisons
                ms, g, _ = select_gamma(keys, ASPECTS, full, senti, **fitkw)
                ss = {a: {"sentiment": sent[a], "without": m_base.quality(a), "with": ms.quality(a)} for a in ASPECTS}
                os_ = overall(ss, T, keys, B=B, ref="without")
                row["heldout_gamma"] = {"gamma": g, "selection": ms.gamma_selection, "with": os_["with"]["mean_spearman"],
                                        "diff": os_["with"]["diff_vs_without"], "ci95": os_["with"]["ci95"]}
            # LLM-only rankers vs press sentiment, each on the phones it has evidence for
            pts = json.loads((ROOT / "results" / "llm_pointwise_scores.json").read_text())
            lo = {}
            for a in ASPECTS:
                ca = [c for c in lc if c["aspect"] == a]
                cov = {x for c in ca for x in (c["winner"], c["loser"])}
                nodes, W = build_matrix(ca, a, keys)
                bt = bradley_terry(nodes, W)
                lo[a] = {"sentiment": sent[a],
                         "LLM pairwise (BT)": {k: s for k, s in bt.items() if k in cov},
                         "LLM pointwise": {k: pts[f"{a}|{k}"] for k in keys if pts.get(f"{a}|{k}") is not None},
                         "press sentiment": {k: s for k, s in zip(nodes, sentiment_prior(nodes, a, expert))
                                             if expert.get((k, a), {}).get("pos", 0) + expert.get((k, a), {}).get("neg", 0) > 0}}
            ol = overall(lo, T, keys, B=B, ref="sentiment")
            row["llm_only_rankers"] = {n: x["mean_spearman"] for n, x in ol.items()}
            row["llm_only_per_aspect"] = {}
            from scipy.stats import spearmanr
            for a in ASPECTS:
                row["llm_only_per_aspect"][a] = {}
                for n, sc in lo[a].items():
                    ks = [k for k in sc if k in T[a]]
                    if len(ks) >= 5 and np.ptp([sc[k] for k in ks]) > 0:
                        row["llm_only_per_aspect"][a][n] = {"rho": round(float(spearmanr([sc[k] for k in ks], [T[a][k] for k in ks]).statistic), 3), "n": len(ks)}
        out["rows"][v] = row
        print(v, json.dumps({k: x for k, x in row.items() if k not in ("llm_only_per_aspect",)}, ensure_ascii=False, default=str), flush=True)
    dump(ROOT / "results" / "llm_pairwise_ablation.json", out, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
