"""E5: does the phone-line graph prior rank phones with few reviews? (real data, spec-sheet proxies as truth)

The smartphones with >= 10 reviews are fitted (the headline real-data cohort, real_rank.load). In each repetition a random
half of them is made sparse: every aspect sentiment count is thinned binomially to a fraction f of its mentions, and each
comparison touching a sparse phone (phone-vs-phone and phone-vs-brand alike) is kept with probability f. We then score, on
the sparse phones only, the Spearman correlation with the spec-sheet proxy, averaged over the four aspects. f = 0 is the
inductive case: a phone with no reviews and no comparisons, ranked from its price, brand and line.

Rankers: EDR + graph (per aspect, averaged over (λ, γ) by Laplace evidence, λ ∈ {0, 1, 3, 10}, refitted on the retained
data of each repetition, as in real_rank.py), EDR (the λ = 0 part of the same average, renormalised), sentiment ranking and price.
Output: results/graph_prior.json, figures/graph_prior.pdf|png
Usage : .venv/bin/python experiments/graph_prior.py [--reps 20]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import phone_graph as PG  # noqa: E402
import real_rank as R  # noqa: E402
import spec_proxies as SP  # noqa: E402
from baselines import sentiment_prior  # noqa: E402
from edr import EDRMixture, edr_graph_bma_per_aspect  # noqa: E402

FRACS = (0.0, 0.1, 0.25, 0.5, 1.0)


def mean_rho(score, T, ids):
    rs = []
    for a in R.ASPECTS:
        c = [k for k in ids if k in T.get(a, {}) and np.isfinite(score[a].get(k, np.nan))]
        if len(c) >= 5:
            rs.append(spearmanr([score[a][k] for k in c], [T[a][k] for k in c]).statistic)
    return float(np.nanmean(rs)) if rs else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--min_reviews", type=int, default=10)
    ap.add_argument("--plot_only", action="store_true", help="redraw the figure from results/graph_prior.json")
    args = ap.parse_args()
    if args.plot_only:
        return plot(json.loads((ROOT / "results" / "graph_prior.json").read_text()))
    allp, prods, senti, comps, groups = R.load(args.min_reviews)
    keys = list(prods)
    dense = [k for k in keys if prods[k]["n_reviews"] >= 10]
    grp = [c for c in comps if (c["winner"] in prods or c["winner"].startswith("group:"))
           and (c["loser"] in prods or c["loser"].startswith("group:")) and not (c["winner"] in prods and c["loser"] in prods)]
    price = {k: v["price"] for k, v in prods.items() if v.get("price")}
    brand = {k: prods[k]["brand"] for k in keys}
    gmap = {b: [k for k in ks if k in prods] for b, ks in groups.items()}
    ent = [c for c in comps if c["winner"] in prods and c["loser"] in prods]
    edges, line = PG.edges(prods)
    T = SP.targets(SP.load(allp), SP.chip_scores())
    kw = dict(price=price, brand=brand, groups=gmap)
    rng = np.random.default_rng(0)
    rows = {f: {"EDR": [], "EDR + graph": [], "sentiment": [], "price only": [], "lam_mean": [], "gamma_mean": []} for f in FRACS}
    log = []
    for rep in range(args.reps):
        sparse = set(rng.choice(dense, len(dense) // 2, replace=False).tolist())
        for f in FRACS:
            s2 = {}
            for (p, a), v in senti.items():
                if p in sparse:
                    v = {"pos": int(rng.binomial(v["pos"], f)), "neg": int(rng.binomial(v["neg"], f))}
                if v["pos"] + v["neg"] > 0:
                    s2[(p, a)] = v
            c2 = [c for c in ent + grp if not ({c["winner"], c["loser"]} & sparse) or rng.random() < f]
            m = edr_graph_bma_per_aspect(keys, R.ASPECTS, c2, s2, edges, lam_grid=R.LAM_GRID, **kw)
            m0 = {}
            for a, mx in m.mix.items():   # plain EDR: the λ = 0 fits of each aspect, averaged over γ by their own evidences
                k0 = [k for k in mx.fits if k[0] == 0.0]
                le = np.array([mx.fits[k].log_evidence for k in k0]); w = np.exp(le - le.max()); w /= w.sum()
                m0[a] = EDRMixture({k: mx.fits[k] for k in k0}, dict(zip(k0, w.tolist())))
            ids = sorted(sparse)
            touching = [c for c in c2 if {c["winner"], c["loser"]} & sparse]
            log.append({"rep": rep, "f": f, "sparse": ids, "comparisons_kept": len(c2), "touching_sparse": len(touching)})
            sc = {"EDR": {a: m0[a].quality(a) for a in R.ASPECTS},
                  "EDR + graph": {a: m.quality(a) for a in R.ASPECTS},
                  "sentiment": {a: dict(zip(keys, sentiment_prior(keys, a, s2))) for a in R.ASPECTS},
                  "price only": {a: {k: price.get(k, np.nan) for k in keys} for a in R.ASPECTS}}
            for n, s in sc.items():
                rows[f][n].append(mean_rho(s, T, ids))
            rows[f]["lam_mean"].append(float(np.mean([sum(l * w for l, w in lp.items()) for lp in m.lam_posterior.values()])))
            rows[f]["gamma_mean"].append(float(np.mean(list(m.gamma_mean().values()))))
        print(f"rep {rep + 1}/{args.reps}: " + "  ".join(f"f={f}: EDR {rows[f]['EDR'][-1]:.2f} graph {rows[f]['EDR + graph'][-1]:.2f}"
                                                         for f in FRACS), flush=True)
    out = {"setup": {"phones_fitted": len(keys), "dense_phones": len(dense), "sparse_per_rep": len(dense) // 2,
                     "reps": args.reps, "gamma": "averaged by evidence per repetition", "graph": PG.stats(prods, edges, line)},
           "by_fraction": {}, "masks": log}
    for f in FRACS:
        d = np.array(rows[f]["EDR + graph"]) - np.array(rows[f]["EDR"])
        out["by_fraction"][str(f)] = {n: {"mean": round(float(np.nanmean(v)), 3), "sd": round(float(np.nanstd(v)), 3)}
                                      for n, v in rows[f].items()}
        out["by_fraction"][str(f)]["graph_minus_edr"] = {"mean": round(float(np.nanmean(d)), 3),
                                                         "share_reps_better": round(float(np.mean(d > 0)), 2)}
    R.dump(ROOT / "results" / "graph_prior.json", out, indent=1)
    print(json.dumps(out["by_fraction"], indent=1))
    plot(out)


def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    style = {"EDR + graph": ("#2459C9", "o", "-"), "EDR": ("#B65418", "s", "-"), "sentiment": ("#6B7280", "^", "--"),
             "price only": ("#9CA3AF", "", ":")}
    for n, (col, mk, ls) in style.items():
        mu = [out["by_fraction"][str(f)][n]["mean"] for f in FRACS]
        ax.plot(FRACS, mu, color=col, marker=mk, ls=ls, lw=2, ms=6, label=n)
    ax.set_xlabel("share of reviews kept for the sparse phones")
    ax.set_ylabel("mean ρ on the sparse phones")
    ax.grid(alpha=0.3, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"graph_prior.{ext}", dpi=200)


if __name__ == "__main__":
    main()
