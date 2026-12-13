"""Reference-free noise estimation for comparative extraction (Dawid & Skene, 1979), feeding per-edge ε into EDR.

Several extractors (rules, Qwen2.5-3B/7B/14B) label the same sentences. A unit is one (sentence, unordered entity pair,
aspect) mentioned by at least one extractor, oriented by its first mention: two comparisons of one pair on different
aspects are two units, as they are two edges of the aspect graphs. Each extractor's vote on a unit is
    fwd (first entity better) | rev (second better) | eq | none (no comparison between these two)
The latent true class is one of the same four. EM estimates class priors and one confusion matrix per extractor without
any gold label. A free 4×4 confusion matrix per extractor is weakly identified with 3–4 extractors, so each matrix is
structured and direction-symmetric (orientation is arbitrary): recall, false-comparison rate, direction flip ε,
'equal' vote for a directional comparison, correct 'equal' vote, and the 'equal' share of false comparisons.

Outputs per extractor: ε = P(vote rev | true fwd) — the flip rate of the noisy Bradley–Terry model — plus precision/recall
of "is there a comparison"; per unit: posterior over the true class, from which an edge's own flip probability
ε_e = P(true rev | votes) / P(true fwd or rev | votes) is passed to EDR (comparison field "eps").

Usage: python src/extractor_ds.py --sys rules=results/silver_14b.jsonl:rule_tuples 3B=results/silver_3b.jsonl \
           7B=results/silver_7b.jsonl [14B=results/silver_14b.jsonl] --out results/extractor_ds.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from extractor_agreement import load, pairs, same

ROOT = Path(__file__).resolve().parent.parent
K = ["fwd", "rev", "eq", "none"]


def vote(tuples_pairs, e1, e2, aspect):
    """An extractor's vote on the unit (e1, e2, aspect) given its pairwise tuples [(subj, obj, label, aspect)]."""
    for s, o, lab, asp in tuples_pairs:
        if asp != aspect:
            continue
        if same(s, e1) and same(o, e2):
            return {"COM+": "fwd", "COM-": "rev", "EQL": "eq"}[lab]
        if same(s, e2) and same(o, e1):
            return {"COM+": "rev", "COM-": "fwd", "EQL": "eq"}[lab]
    return "none"


def build_units(systems):
    """systems: {name: {sentence id: [tuples]}} → units [(sid, e1, e2, aspect)] and votes [units × systems] (class index)."""
    names = list(systems)
    ids = sorted(set.intersection(*[set(v) for v in systems.values()]))
    units, V = [], []
    for sid in ids:
        P = {n: pairs(systems[n][sid]) for n in names}
        seen = []
        for n in names:
            for s, o, _, asp in P[n]:
                if any(asp == x and ((same(s, a) and same(o, b)) or (same(s, b) and same(o, a))) for a, b, x in seen):
                    continue
                seen.append((s, o, asp))
                units.append((sid, s, o, asp))
                V.append([K.index(vote(P[m], s, o, asp)) for m in names])
    return names, units, np.array(V, dtype=int).reshape(-1, len(names))


def _confusion(N, a=1.0):
    """Structured, direction-symmetric confusion matrix from expected counts N[true, vote] (4×4), with pseudo-counts a.
    Parameters: d recall, f false-comparison rate, eps direction flip, q 'equal' vote for a directional comparison,
    r correct 'equal' vote, h 'equal' share of false comparisons."""
    cmp_rows = N[:3]
    d = (cmp_rows[:, :3].sum() + a) / (cmp_rows.sum() + 2 * a)
    f = (N[3, :3].sum() + a) / (N[3].sum() + 2 * a)
    corr, flp, eqc = N[0, 0] + N[1, 1], N[0, 1] + N[1, 0], N[0, 2] + N[1, 2]
    eps = (flp + a) / (corr + flp + 2 * a)
    q = (eqc + a) / (corr + flp + eqc + 2 * a)
    r = (N[2, 2] + a) / (N[2, :3].sum() + 2 * a)
    h = (N[3, 2] + a) / (N[3, :3].sum() + 2 * a)
    C = np.array([[d * (1 - q) * (1 - eps), d * (1 - q) * eps, d * q, 1 - d],
                  [d * (1 - q) * eps, d * (1 - q) * (1 - eps), d * q, 1 - d],
                  [d * (1 - r) / 2, d * (1 - r) / 2, d * r, 1 - d],
                  [f * (1 - h) / 2, f * (1 - h) / 2, f * h, 1 - f]])
    return C, {"recall": d, "false_comparison_rate": f, "epsilon": eps, "eq_for_directional": q, "eq_correct": r}


def dawid_skene(V, n_iter=500, smooth=1.0):
    """EM for the latent-class model with structured confusions (see _confusion). V: [units × annotators] class indices.
    The class prior is constrained to P(fwd) = P(rev): unit orientation is arbitrary.
    Returns (posterior T [units × K], confusions [annotators × K × K], per-annotator parameters, prior)."""
    U, J = V.shape
    T = np.zeros((U, len(K)))
    for k in range(len(K)):                                   # init: majority vote
        T[:, k] = (V == k).sum(1)
    T = (T + 1e-3) / (T + 1e-3).sum(1, keepdims=True)
    for _ in range(n_iter):
        prior = T.sum(0) + smooth
        prior[:2] = prior[:2].mean()
        prior /= prior.sum()
        C, par = np.zeros((J, len(K), len(K))), []
        for j in range(J):
            N = np.stack([T[V[:, j] == l].sum(0) for l in range(len(K))], 1)   # N[true, vote]
            C[j], pj = _confusion(N, smooth)
            par.append(pj)
        logT = np.log(prior)[None, :] + sum(np.log(C[j][:, V[:, j]]).T for j in range(J))
        T_new = np.exp(logT - logT.max(1, keepdims=True)); T_new /= T_new.sum(1, keepdims=True)
        if np.abs(T_new - T).max() < 1e-8:
            T = T_new; break
        T = T_new
    return T, C, par, prior


def simulate(n_units=400, eps=(0.25, 0.2, 0.1, 0.05), rec=(0.15, 0.5, 0.6, 0.6), fcr=(0.02, 0.3, 0.15, 0.1), seed=0):
    """Synthetic votes from the generative model, to check that EM recovers ε (python src/extractor_ds.py --selftest)."""
    rng = np.random.default_rng(seed)
    truth = rng.choice(4, n_units, p=[0.3, 0.3, 0.1, 0.3])
    V = np.zeros((n_units, len(eps)), int)
    for j, (e, d, f) in enumerate(zip(eps, rec, fcr)):
        q, r, h = 0.05, 0.7, 0.2
        C = np.array([[d * (1 - q) * (1 - e), d * (1 - q) * e, d * q, 1 - d], [d * (1 - q) * e, d * (1 - q) * (1 - e), d * q, 1 - d],
                      [d * (1 - r) / 2, d * (1 - r) / 2, d * r, 1 - d], [f * (1 - h) / 2, f * (1 - h) / 2, f * h, 1 - f]])
        V[:, j] = [rng.choice(4, p=C[t]) for t in truth]
    keep = (V != 3).any(1)                                  # units exist only if some extractor mentions the pair
    return V[keep], truth[keep]


def fit(systems):
    names, units, V = build_units(systems)
    T, C, par, prior = dawid_skene(V)
    stats = {n: {k: round(float(v), 3) for k, v in par[j].items()} for j, n in enumerate(names)}
    return names, units, V, T, stats


def edge_eps(T):
    """Per unit: probability that the 'fwd' orientation is wrong, among directional classes."""
    return T[:, 1] / np.clip(T[:, 0] + T[:, 1], 1e-9, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sys", nargs="+", help="name=path[:field]")
    ap.add_argument("--out", default="results/extractor_ds.json")
    ap.add_argument("--selftest", action="store_true", help="recover known ε from simulated votes")
    ap.add_argument("--edges_out", default=None, help="per-unit posteriors (jsonl: id, e1, e2, p_fwd, p_rev, p_eq, p_none) for pipeline_real")
    args = ap.parse_args()
    if args.selftest:
        for seed in range(3):
            V, truth = simulate(seed=seed)
            T, _, par, _ = dawid_skene(V)
            maj = np.array([np.bincount(v, minlength=4).argmax() for v in V])
            print(f"seed {seed}: units={len(V)} ε true (.25,.2,.1,.05) → est", [round(float(p["epsilon"]), 3) for p in par],
                  f" accuracy DS={np.mean(T.argmax(1) == truth):.3f} majority={np.mean(maj == truth):.3f}")
        return
    systems = {s.split("=", 1)[0]: load(s.split("=", 1)[1]) for s in args.sys}
    names, units, V, T, stats = fit(systems)
    res = {"systems": names, "n_units": len(units), "class_prior": dict(zip(K, np.round(T.mean(0), 3).tolist())),
           "per_extractor": stats}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    (ROOT / args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if args.edges_out:
        with open(ROOT / args.edges_out, "w") as f:
            for (sid, e1, e2, asp), t in zip(units, T):
                f.write(json.dumps({"id": sid, "e1": e1, "e2": e2, "aspect": asp, **{f"p_{k}": round(float(x), 4) for k, x in zip(K, t)}},
                                   ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
