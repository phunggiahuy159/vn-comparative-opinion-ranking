"""E4: multi-source identification of price-relativity — can expert sentiment replace scarce head-to-head comparisons?

Buyers judge relative to the expectation set by price and brand (γ_b); expert reviewers judge on an absolute scale (γ_x = 0).
Both sentiment sources share the latent quality θ, so the buyer/expert sentiment gap as a function of the expectation ê
identifies γ_b. EDR-MS anchors γ_expert = 0 and learns γ_buyer jointly; no comparisons are needed to referee γ.

World: experiments/synthetic.py world() (40 phones, 6 brands, hedonic market, buyer sentiment, comparisons with ε = 0.1) plus
expert sentiment: mentions per phone ~ Poisson(λ · 2σ(z_price)) — experts cover expensive phones more — with
P(+) = σ(α_x (q − γ_x ê) + b_x), α_x = 1.5, b_x = 0.3. The anchor is deliberately misspecified in one condition (γ_x = 0.3).

E4a  grid: γ_b ∈ {0, .5, .8} × comparisons/aspect m ∈ {20 (real-data regime), 300} × true γ_x ∈ {0, .3}     (10 seeds)
E4c  informativeness: expert scale α_x ∈ {0 (noise), .5, 1.5} at γ_b ∈ {0, .8}, m = 20                       (10 seeds)
E4b  expert coverage sweep: λ ∈ {1, 2, 5, 10} mentions per phone at γ_b = .8, m = 20                          (10 seeds)
Estimators of γ: held-out comparisons (needs comparisons), joint MAP, and Bayesian model averaging over a γ grid weighted
by the Laplace evidence (BMA; src/edr.py edr_bma). Metrics: Spearman ρ against true quality (BATTERY), |γ̂_buyer − γ_b|.
Output: results/synthetic/e4_multisource.json, figures/multisource.pdf|png
Usage : .venv/bin/python experiments/multisource.py [--quick]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "experiments"))
from baselines import build_matrix, prank, sentiment_prior  # noqa: E402
from edr import EDR, edr_bma, edr_ms_gated_per_aspect, select_gamma  # noqa: E402
import synthetic as S  # noqa: E402

OUT, FIG = ROOT / "results" / "synthetic", ROOT / "figures"


def add_experts(W, seed, lam=5.0, gamma_x=0.0, alpha_x=1.5, b_x=0.3):
    rng = np.random.default_rng(10_000 + seed)
    cover = 2 / (1 + np.exp(-W["z"]))                                   # 0..2, pricier phones get more expert coverage
    ex = {}
    for ai, a in enumerate(S.AS):
        for i, p in enumerate(W["prods"]):
            k = rng.poisson(lam * cover[i])
            pr = 1 / (1 + np.exp(-(alpha_x * (W["q"][i, ai] - gamma_x * W["ehat"][i, ai]) + b_x)))
            pos = rng.binomial(k, pr)
            ex[(p, a)] = {"pos": int(pos), "neg": int(k - pos)}
    return ex


def evaluate(W, ex, gamma_b):
    P, a = W["prods"], "BATTERY"
    truth = W["q"][:, 0]
    rho = lambda s: float(spearmanr([s[p] for p in P], truth).statistic)
    ent = [c for c in W["comps"] if not c["brand_level"]]
    nodes, M = build_matrix(ent, a, P)
    pooled = {k: {"pos": W["senti"][k]["pos"] + ex[k]["pos"], "neg": W["senti"][k]["neg"] + ex[k]["neg"]} for k in W["senti"]}
    r = {"price only": rho(W["price"]),
         "buyer sentiment": rho(dict(zip(nodes, sentiment_prior(nodes, a, W["senti"])))),
         "expert sentiment": rho(dict(zip(nodes, sentiment_prior(nodes, a, ex)))),
         "pooled sentiment": rho(dict(zip(nodes, sentiment_prior(nodes, a, pooled)))),
         "pRank": rho(prank(nodes, M, a, W["senti"]))}
    kw = dict(price=W["price"], brand=W["brand"], groups=W["groups"])
    msk = dict(kw, extra_senti={"expert": ex}, anchor={"expert": 0.0})
    gam = lambda m: m.summary()["gamma(price-relativity)"][a]
    m, g, _ = select_gamma(P, S.AS, W["comps"], W["senti"], **kw)
    r["EDR, γ by held-out comparisons"] = rho(m.quality(a)); r["_g_cv"] = abs(g - gamma_b)
    m = EDR().fit(P, S.AS, W["comps"], W["senti"], **kw)
    r["EDR, γ joint MAP"] = rho(m.quality(a)); r["_g_joint"] = abs(gam(m) - gamma_b)
    m = edr_bma(P, S.AS, W["comps"], W["senti"], **kw)
    r["EDR, γ averaged (BMA)"] = rho(m.quality(a)); r["_g_bma"] = abs(m.gamma_mean() - gamma_b)
    m = EDR(anchor={"expert": 0.0}).fit(P, S.AS, W["comps"], W["senti"], extra_senti={"expert": ex}, **kw)
    r["EDR-MS, γ joint MAP"] = rho(m.quality(a)); r["_g_ms_joint"] = abs(gam(m) - gamma_b)
    m = edr_bma(P, S.AS, W["comps"], W["senti"], **msk)
    r["EDR-MS, γ averaged (BMA)"] = rho(m.quality(a)); r["_g_ms_bma"] = abs(m.gamma_mean() - gamma_b)
    m = EDR(price_relative=False).fit(P, S.AS, W["comps"], W["senti"], extra_senti={"expert": ex}, **kw)
    r["EDR-MS, γ = 0"] = rho(m.quality(a))
    m = edr_ms_gated_per_aspect(P, [a], W["comps"], W["senti"], {"expert": ex}, {"expert": 0.0}, **kw)
    r["EDR-MS, relevance-gated"] = rho(m.quality(a)); r["_w_rel"] = m.relevance()[a]["weight"]
    return r


def gamma_recovery(seeds, grid_true=(0.0, 0.25, 0.5, 0.75, 1.0), m=20):
    """Raw γ̂_buyer per estimator against the true γ_b (sparse regime, experts absolute): is γ identified?"""
    out = {}
    for gb in grid_true:
        est = {"joint MAP (buyers)": [], "held-out comparisons (buyers)": [], "posterior mean (buyers)": [],
               "posterior mean (multi-source)": []}
        for s in seeds:
            W = S.world(s, gamma=gb, m=m)
            ex = add_experts(W, s)
            kw = dict(price=W["price"], brand=W["brand"], groups=W["groups"])
            est["joint MAP (buyers)"].append(float(EDR().fit(W["prods"], S.AS, W["comps"], W["senti"], **kw).summary()["gamma(price-relativity)"]["BATTERY"]))
            est["held-out comparisons (buyers)"].append(float(select_gamma(W["prods"], S.AS, W["comps"], W["senti"], **kw)[1]))
            est["posterior mean (buyers)"].append(edr_bma(W["prods"], S.AS, W["comps"], W["senti"], **kw).gamma_mean())
            est["posterior mean (multi-source)"].append(edr_bma(W["prods"], S.AS, W["comps"], W["senti"], extra_senti={"expert": ex},
                                                                anchor={"expert": 0.0}, **kw).gamma_mean())
        out[str(gb)] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in est.items()}
        print(f"γb={gb}: " + "  ".join(f"{k}={v[0]:.2f}±{v[1]:.2f}" for k, v in out[str(gb)].items()), flush=True)
    return out


def informativeness(seeds, m=20):
    """E4c: what EDR-MS loses when the expert source carries little or no quality signal (α_x → 0)."""
    out = {}
    for gb in (0.0, 0.8):
        for ax in (0.0, 0.5, 1.5):
            runs = []
            for s in seeds:
                W = S.world(s, gamma=gb, m=m)
                runs.append(evaluate(W, add_experts(W, s, alpha_x=ax), gb))
            out[f"gb={gb}|ax={ax}"] = agg(runs)
            print(f"E4c γb={gb} α_x={ax}: " + "  ".join(f"{k}={v[0]:.3f}" for k, v in out[f"gb={gb}|ax={ax}"].items()
                                                       if not k.startswith("_")), flush=True)
    return out


def agg(runs):
    keys = runs[0].keys()
    return {k: [float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))] for k in keys}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--gamma_only", action="store_true", help="only the γ-recovery study (adds to the saved results)")
    ap.add_argument("--plots", action="store_true", help="only redraw the figure from the saved results")
    ap.add_argument("--informativeness_only", action="store_true", help="only E4c (adds to the saved results)")
    args = ap.parse_args()
    seeds = range(3 if args.quick else 10)
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)
    path = OUT / "e4_multisource.json"
    if args.plots:
        return figure(json.loads(path.read_text()))
    if args.informativeness_only:
        res = json.loads(path.read_text())
        res["informativeness"] = informativeness(seeds)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        return
    if args.gamma_only:
        res = json.loads(path.read_text())
        res["gamma_recovery"] = gamma_recovery(seeds)
        path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        return figure(res)
    res = {"grid": {}, "coverage": {}}
    for gb in (0.0, 0.5, 0.8):
        for m in (20, 300):
            for gx in (0.0, 0.3):
                runs = []
                for s in seeds:
                    W = S.world(s, gamma=gb, m=m)
                    runs.append(evaluate(W, add_experts(W, s, gamma_x=gx), gb))
                res["grid"][f"gb={gb}|m={m}|gx={gx}"] = agg(runs)
                a = res["grid"][f"gb={gb}|m={m}|gx={gx}"]
                print(f"γb={gb} m={m:3d} γx={gx}: " + "  ".join(f"{k}={v[0]:.3f}" for k, v in a.items()), flush=True)
    res["gamma_recovery"] = gamma_recovery(seeds)
    res["informativeness"] = informativeness(seeds)
    for lam in (1, 2, 5, 10):
        runs = []
        for s in seeds:
            W = S.world(s, gamma=0.8, m=20)
            runs.append(evaluate(W, add_experts(W, s, lam=lam), 0.8))
        res["coverage"][str(lam)] = agg(runs)
        print(f"coverage λ={lam}: " + "  ".join(f"{k}={v[0]:.3f}" for k, v in res["coverage"][str(lam)].items()), flush=True)
    (OUT / "e4_multisource.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    figure(res)


def figure(res):
    import matplotlib.pyplot as plt
    S._style()
    lams = [1, 2, 5, 10]
    sty = {"EDR-MS, γ averaged (BMA)": dict(color="#2a78d6", ls="-", marker="o", lw=1.7),
           "EDR, γ by held-out comparisons": dict(color="#1baf7a", ls="--", marker="s", lw=1.3, mfc="white"),
           "pooled sentiment": dict(color="#eb6834", ls=":", marker="^", lw=1.5, mfc="white"),
           "price only": dict(color="#8a8984", ls="-.", marker=None, lw=1.1)}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k, st in sty.items():
        mu = [res["coverage"][str(l)][k][0] for l in lams]; sd = [res["coverage"][str(l)][k][1] / np.sqrt(10) for l in lams]
        ax[0].errorbar(lams, mu, yerr=sd, label=k.replace("EDR, γ by held-out comparisons", "EDR, buyers only").replace("EDR-MS, γ averaged (BMA)", "EDR-MS (ours)"), capsize=2, ms=4, **st)
    ax[0].set_xscale("log"); ax[0].set_xticks(lams); ax[0].set_xticklabels(lams)
    ax[0].set_xlabel("expert mentions per phone (λ)"); ax[0].set_ylabel("Spearman ρ vs. true quality")
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    gr = res.get("gamma_recovery")
    if gr:
        xs = sorted(gr, key=float)
        gsty = {"joint MAP (buyers)": ("#8a8984", "-.", "s"), "held-out comparisons (buyers)": ("#1baf7a", "--", "D"),
                "posterior mean (buyers)": ("#eb6834", ":", "^"), "posterior mean (multi-source)": ("#2a78d6", "-", "o")}
        ax[1].plot([0, 1], [0, 1], color="#cccccc", lw=0.8, zorder=0)
        for k, (col, ls, mk) in gsty.items():
            ax[1].errorbar([float(x) for x in xs], [gr[x][k][0] for x in xs], yerr=[gr[x][k][1] / np.sqrt(10) for x in xs],
                           color=col, ls=ls, marker=mk, ms=4, capsize=2, label=k, mfc="white" if k != "posterior mean (multi-source)" else col)
        ax[1].set_xlabel("true buyer price-relativity γ"); ax[1].set_ylabel("estimated γ")
        ax[1].set_xlim(-0.05, 1.05); ax[1].set_ylim(-0.05, 1.05)
        ax[1].legend(fontsize=6.3, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"multisource.{ext}", dpi=200)


if __name__ == "__main__":
    main()
