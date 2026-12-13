"""Controlled test of what the press comparisons add to EDR on real data.

Each row holds the fitting procedure fixed and changes only the comparison set: buyer comparisons only, or buyer + press
comparisons. Same phones, buyer sentiment, proxies and bootstrap draws in every cell; plain EDR (no graph prior, no press
sentiment). The paired interval is for (buyer + press) − (buyer only) within a row.

Rows: joint EDR with γ averaged by Laplace evidence (the main procedure when there are too few usable comparisons to choose
γ on held-out data), joint EDR at each fixed γ of the grid, and per-aspect Bayesian averaging over γ (aspects fitted
separately, so the phone effect μ is not shared).

Output: results/press_ablation.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import spec_proxies as SP  # noqa: E402
from baselines import build_matrix, sentiment_prior  # noqa: E402
from edr import EDR, edr_bma_per_aspect, edr_joint_bma, usable_comparisons  # noqa: E402
from real_rank import ASPECTS, dump, load, overall  # noqa: E402


def comp_sets(prods, comps):
    ent = [c for c in comps if c["winner"] in prods and c["loser"] in prods]
    grp = [c for c in comps if (c["winner"] in prods or c["winner"].startswith("group:"))
           and (c["loser"] in prods or c["loser"].startswith("group:")) and c not in ent]
    return ent + grp


def main(B=2000):
    allp, prods, senti, comps, groups = load(10)
    keys = list(prods)
    full = comp_sets(prods, comps)
    buyer = [c for c in full if c.get("source") != "expert"]
    T = SP.targets(SP.load(allp), SP.chip_scores())
    fitkw = dict(price={k: v["price"] for k, v in prods.items() if v.get("price")}, brand={k: prods[k]["brand"] for k in keys},
                 groups={b: [k for k in ks if k in prods] for b, ks in groups.items()})
    sent = {}
    for a in ASPECTS:
        nodes, _ = build_matrix([], a, keys)
        sent[a] = dict(zip(nodes, sentiment_prior(nodes, a, senti)))

    def fixed(cs, g):
        return EDR(gamma=g).fit(keys, ASPECTS, cs, senti, **fitkw)

    rows = {"joint, γ averaged by evidence": lambda cs: edr_joint_bma(keys, ASPECTS, cs, senti, **fitkw)}
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        rows[f"joint, fixed γ = {g:g}"] = (lambda g_: lambda cs: fixed(cs, g_))(g)
    rows["per-aspect, γ averaged by evidence"] = lambda cs: edr_bma_per_aspect(keys, ASPECTS, cs, senti, **fitkw)

    out = {"phones": len(keys), "comparisons": {"buyer": len(buyer), "buyer + press": len(full)},
           "usable_for_gamma": {"buyer": len(usable_comparisons(buyer, keys, ASPECTS)),
                                "buyer + press": len(usable_comparisons(full, keys, ASPECTS))},
           "rows": {}}
    for name, fit in rows.items():
        mb, mf = fit(buyer), fit(full)
        scores = {a: {"sentiment": sent[a], "buyer only": mb.quality(a), "buyer + press": mf.quality(a)} for a in ASPECTS}
        o = overall(scores, T, keys, B=B, ref="buyer only")
        row = {"buyer only": o["buyer only"]["mean_spearman"], "buyer + press": o["buyer + press"]["mean_spearman"],
               "diff": o["buyer + press"]["diff_vs_buyer only"], "ci95": o["buyer + press"]["ci95"]}
        if hasattr(mf, "post"):
            row["gamma_mean"] = {"buyer only": round(mb.gamma_mean(), 3), "buyer + press": round(mf.gamma_mean(), 3)}
        out["rows"][name] = row
        print(f"{name:38s} buyer only {row['buyer only']:.3f}  + press {row['buyer + press']:.3f}  "
              f"Δ {row['diff']:+.3f} [{row['ci95'][0]:+.3f}, {row['ci95'][1]:+.3f}]", flush=True)
    dump(ROOT / "results" / "press_ablation.json", out, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
