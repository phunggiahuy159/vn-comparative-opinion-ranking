"""Direct test of price-relative sentiment on real data, and buyer vs. press positivity.

1. Per aspect, a binomial GLM over phones:  logit P(+) = b0 + b1 z(spec proxy) + b2 z(log price).
   Expectation--disconfirmation predicts b2 < 0: at equal spec, a pricier phone disappoints more often.
   Standard errors are quasi-binomial (scaled by the Pearson dispersion when it exceeds 1).
2. Positive share of buyer vs. expert aspect mentions, on all phones and on phones covered by both sources,
   with 95% bootstrap CIs over phones.

Input : data/real_graph.json, data/expert_senti.json, spec proxies (src/spec_proxies.py)
Output: results/price_relativity.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
import real_rank as R  # noqa: E402
import spec_proxies as SP  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ASPECTS = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() or 1.0)


def binom_glm(X, k, n):
    """MLE of a binomial logit model; returns coef, quasi-binomial SE, Wald p, dispersion."""
    def nll(b):
        eta = X @ b
        return -(k * eta - n * np.logaddexp(0, eta)).sum()

    def grad(b):
        p = 1 / (1 + np.exp(-(X @ b)))
        return -X.T @ (k - n * p)

    b = minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS").x
    p = 1 / (1 + np.exp(-(X @ b)))
    info = X.T @ (X * (n * p * (1 - p))[:, None])
    df = len(k) - X.shape[1]
    phi = float(((k - n * p) ** 2 / (n * p * (1 - p))).sum() / df) if df > 0 else 1.0
    se = np.sqrt(np.diag(np.linalg.inv(info)) * max(phi, 1.0))
    return b, se, 2 * norm.sf(np.abs(b / se)), phi


def share_ci(counts, rng, B=2000):
    """Pooled positive share over phones with a phone-level bootstrap CI."""
    c = np.array([[v["pos"], v["neg"]] for v in counts if v["pos"] + v["neg"] > 0], float)
    if not len(c):
        return None
    est = c[:, 0].sum() / c.sum()
    bs = []
    for _ in range(B):
        s = c[rng.integers(0, len(c), len(c))]
        bs.append(s[:, 0].sum() / s.sum())
    return {"share": float(est), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "phones": int(len(c)), "mentions": int(c.sum())}


def main(min_reviews=10, min_mentions=3, seed=0):
    allp, prods, senti, _, _ = R.load(min_reviews)
    T = SP.targets(SP.load(allp), SP.chip_scores())
    out = {"min_reviews": min_reviews, "min_mentions": min_mentions, "glm": {}, "positivity": {}}
    pooled = []
    for a in ASPECTS:
        rows = [(senti[(p, a)]["pos"], senti[(p, a)]["pos"] + senti[(p, a)]["neg"], T[a][p], np.log(prods[p]["price"]))
                for p in prods if (p, a) in senti and p in T.get(a, {}) and prods[p].get("price")
                and senti[(p, a)]["pos"] + senti[(p, a)]["neg"] >= min_mentions]
        if len(rows) < 6:
            continue
        k, n, q, lp = (np.array(c, float) for c in zip(*rows))
        X = np.column_stack([np.ones(len(k)), z(q), z(lp)])
        b, se, pv, phi = binom_glm(X, k, n)
        out["glm"][a] = {"n_phones": len(k), "mentions": int(n.sum()), "corr_spec_price": float(np.corrcoef(q, lp)[0, 1]),
                         "spec": [float(b[1]), float(se[1]), float(pv[1])], "log_price": [float(b[2]), float(se[2]), float(pv[2])],
                         "dispersion": phi}
        pooled += [(a, *r) for r in zip(k, n, z(q), z(lp))]
    if pooled:   # aspect intercepts, common slopes
        A = sorted({r[0] for r in pooled})
        X = np.array([[1.0, r[3], r[4]] + [float(r[0] == x) for x in A[1:]] for r in pooled])
        k = np.array([r[1] for r in pooled]); n = np.array([r[2] for r in pooled])
        b, se, pv, phi = binom_glm(X, k, n)
        out["glm"]["POOLED"] = {"n_phones": len(k), "mentions": int(n.sum()), "spec": [float(b[1]), float(se[1]), float(pv[1])],
                                "log_price": [float(b[2]), float(se[2]), float(pv[2])], "dispersion": phi}

    ex = {}
    p_ex = ROOT / "data" / "expert_senti.json"
    if p_ex.exists():
        for key, v in json.loads(p_ex.read_text()).items():
            p, a = key.split("|")
            ex[(p, a)] = v
    rng = np.random.default_rng(seed)
    allsenti = {}
    g = json.loads((ROOT / "data" / "real_graph.json").read_text())
    for key, v in g["senti"].items():
        p, a = key.split("|")
        allsenti[(p, a)] = v
    for a in ASPECTS + ["DESIGN"]:
        buy = {p: v for (p, aa), v in allsenti.items() if aa == a}
        exp = {p: v for (p, aa), v in ex.items() if aa == a}
        both = [p for p in exp if p in buy and buy[p]["pos"] + buy[p]["neg"] > 0 and exp[p]["pos"] + exp[p]["neg"] > 0]
        out["positivity"][a] = {"buyer": share_ci(buy.values(), rng), "expert": share_ci(exp.values(), rng),
                                "buyer_same_phones": share_ci([buy[p] for p in both], rng),
                                "expert_same_phones": share_ci([exp[p] for p in both], rng)}
    (ROOT / "results" / "price_relativity.json").write_text(json.dumps(out, indent=1))
    print(f"{'aspect':12s} {'n':>3s} {'corr':>5s}  {'spec':>14s}  {'log price':>14s}  phi")
    for a, r in out["glm"].items():
        print(f"{a:12s} {r['n_phones']:3d} {r.get('corr_spec_price', float('nan')):5.2f}  "
              f"{r['spec'][0]:+.2f} (p={r['spec'][2]:.3f})  {r['log_price'][0]:+.2f} (p={r['log_price'][2]:.3f})  {r['dispersion']:.2f}")
    for a, r in out["positivity"].items():
        f = lambda s: f"{s['share']:.2f} [{s['ci'][0]:.2f},{s['ci'][1]:.2f}] ({s['phones']})" if s else "-"
        print(f"{a:12s} buyer {f(r['buyer'])}  expert {f(r['expert'])}  | same phones: buyer {f(r['buyer_same_phones'])}  expert {f(r['expert_same_phones'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_reviews", type=int, default=10)
    ap.add_argument("--min_mentions", type=int, default=3)
    a = ap.parse_args()
    main(a.min_reviews, a.min_mentions)
