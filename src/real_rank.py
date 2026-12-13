"""Rank real products per aspect with all rankers; evaluate against benchmarks when available.

Input : data/real_graph.json (from pipeline_real.py), optional data/benchmarks.csv
        benchmarks.csv columns: product_key,name,price_vnd,battery_gsmarena_h,camera_dxomark,perf_antutu,screen_dxomark
Output: results/real_rankings.json, results/real_eval.json; prints top-10 per aspect with rank intervals.
Without benchmarks it still reports held-out comparison accuracy (5-fold) — a ground-truth-free check.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from edr import (EDR, edr_bma_per_aspect, edr_graph, edr_graph_bma_per_aspect, edr_joint_bma,  # noqa: E402
                 edr_ms_gated_per_aspect, select_gamma, usable_comparisons)
import phone_graph as PG  # noqa: E402
from baselines import bootstrap_ci, bradley_terry, build_matrix, hits, pagerank, prank, sentiment_prior  # noqa: E402
import spec_proxies as SP  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BENCH_COL = {"BATTERY": "battery_gsmarena_h", "CAMERA": "camera_dxomark", "PERFORMANCE": "perf_antutu", "SCREEN": "screen_dxomark"}
ASPECTS = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]
MIN_USABLE = 15                 # usable comparisons needed to choose γ on held-out data
LAM_GRID = (0.0, 1.0, 3.0, 10.0)


def jclean(x):
    """JSON-safe copy: NaN/inf → null (json.dumps would write the non-standard NaN)."""
    if isinstance(x, dict):
        return {k: jclean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jclean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def dump(path, obj, **kw):
    path.write_text(json.dumps(jclean(obj), allow_nan=False, **kw))


SNAPSHOT = False   # --snapshot: read the text-free snapshot/ (src/make_snapshot.py) instead of data/


def proxies_of(allp):
    """Parsed spec proxies: from the crawled spec sheets, or stored in the snapshot."""
    if SNAPSHOT:
        return {k: v["proxies"] for k, v in allp.items() if v.get("proxies")}
    return SP.load(allp)


def load(min_reviews, tag=""):
    base = ROOT / ("snapshot" if SNAPSHOT else "data")
    g = json.loads((base / (f"real_graph_{tag}.json" if tag else "real_graph.json")).read_text())
    # ranked cohort: smartphones (Android/iOS spec sheet) with at least min_reviews reviews; feature phones would bend the
    # hedonic price curve and have no proxy
    px = proxies_of(g["products"])
    prods = {k: v for k, v in g["products"].items() if v["n_reviews"] >= min_reviews and (px.get(k) or {}).get("smartphone")}
    senti = {}
    for k, v in g["senti"].items():
        p, a = k.split("|")
        if p in prods:
            senti[(p, a)] = {"pos": v["pos"], "neg": v["neg"]}
    groups = {}
    for k, v in g["products"].items():
        groups.setdefault(v["brand"], []).append(k)
    comps = [c for c in g["comps"]]
    # external / brand nodes stay as extra graph nodes for BT-style rankers
    return g["products"], prods, senti, comps, groups


def bench():
    p = ROOT / "data" / "benchmarks.csv"
    if not p.exists():
        return {}
    out = {}
    for r in csv.DictReader(open(p)):
        for a, col in BENCH_COL.items():
            if r.get(col):
                out.setdefault(a, {})[r["product_key"]] = float(r[col])
    return out


def overall(scores, T, keys, B=2000, seed=0, ref="sentiment"):
    """Mean Spearman ρ over the proxy-evaluated aspects, and each ranker's difference to a reference ranker with a paired
    bootstrap CI. Each draw resamples phone ids once and carries every aspect a drawn phone has a proxy for, so aspects
    stay correlated as in the data; the same draw is used for every ranker. The interval conditions on the fitted scores
    (extraction and model-selection uncertainty are not included)."""
    rng = np.random.default_rng(seed)
    asp = [a for a in scores if len([k for k in keys if k in T.get(a, {})]) >= 8]
    names = [n for n in scores[asp[0]] if all(n in scores[a] for a in asp)] if asp else []
    if ref not in names:
        return {}

    def rho(a, n, idx):
        r, t = scores[a][n], T[a]
        x = np.array([r.get(k, np.nan) for k in idx], float); y = np.array([t[k] for k in idx], float)
        ok = np.isfinite(x)
        return spearmanr(x[ok], y[ok]).statistic if ok.sum() >= 5 and np.ptp(x[ok]) > 0 else np.nan

    common = {a: [k for k in keys if k in T[a]] for a in asp}
    point = {n: np.mean([rho(a, n, common[a]) for a in asp]) for n in names}
    union = [k for k in keys if any(k in T[a] for a in asp)]
    draws = {n: [] for n in names}
    for _ in range(B):
        draw = rng.choice(union, len(union), replace=True)
        idx = {a: [k for k in draw if k in T[a]] for a in asp}
        r = {n: np.nanmean([rho(a, n, idx[a]) for a in asp]) for n in names}
        for n in names:
            draws[n].append(r[n] - r[ref])
    out = {}
    for n in names:
        if not np.isfinite(point[n]):
            continue
        d = np.array(draws[n]); d = d[np.isfinite(d)]
        out[n] = {"mean_spearman": round(float(point[n]), 3), f"diff_vs_{ref}": round(float(point[n] - point[ref]), 3),
                  "ci95": [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)],
                  "aspects": len(asp)}
    return out


def borda(rankers, keys):
    """Borda count over partial rankings (the meta-search combination by rank positions). Each ranking scores the phones it
    covers by normalised position, (m − i)/(m − 1) for position i of m (ties share the average), and gives every phone it does
    not cover the neutral midpoint 0.5, so coverage by a source neither helps nor hurts a phone."""
    from scipy.stats import rankdata
    tot = {k: 0.0 for k in keys}
    for sc in rankers:
        cov = [k for k in keys if k in sc and np.isfinite(sc[k])]
        if len(cov) < 2:
            continue
        pts = (rankdata([sc[k] for k in cov]) - 1) / (len(cov) - 1)          # 0 (worst) … 1 (best)
        got = dict(zip(cov, pts))
        for k in keys:
            tot[k] += got.get(k, 0.5)
    return tot


def ndcg_at(score, truth, keys, k=5):
    """NDCG@k with graded relevance = percentile rank of the true value (0 … 1): rewards getting the top phones right.
    Tie-aware (McSherry and Najork 2008): phones with equal scores share the mean relevance of their tie group over the
    positions the group occupies, so the result does not depend on input order. All scores equal gives the chance level."""
    from scipy.stats import rankdata
    ks = [p for p in keys if p in truth and np.isfinite(score.get(p, np.nan))]
    if len(ks) < 2 * k:
        return np.nan
    rel = dict(zip(ks, (rankdata([truth[p] for p in ks]) - 1) / (len(ks) - 1)))
    disc = 1 / np.log2(np.arange(2, len(ks) + 2))
    groups = {}
    for p in ks:
        groups.setdefault(round(float(score[p]), 12), []).append(rel[p])
    dcg, pos = 0.0, 0
    for sc in sorted(groups, reverse=True):
        g = groups[sc]
        if pos < k:
            dcg += np.mean(g) * disc[pos:min(pos + len(g), k)].sum()
        pos += len(g)
    ideal = np.dot(sorted(rel.values(), reverse=True)[:k], disc[:k])
    return float(dcg / ideal)


def overall_extra(scores, T, keys):
    """Mean NDCG@5 over the proxy-evaluated aspects (top of the list, as a shopper reads it)."""
    asp = [a for a in scores if len([k for k in keys if k in T.get(a, {})]) >= 8]
    names = [n for n in scores[asp[0]] if all(n in scores[a] for a in asp)] if asp else []
    out = {}
    for n in names:
        v = [ndcg_at(scores[a][n], T[a], keys) for a in asp]
        out[n] = {"ndcg@5": round(float(np.nanmean(v)), 3), "by_aspect": dict(zip(asp, [round(x, 3) for x in v]))}
    return out


def main(min_reviews=10, buyer_comps_only=False, tag="", press="", llm=""):
    allp, prods, senti, comps, groups = load(min_reviews, tag)
    if llm:   # LLM pairwise-judge comparisons (src/llm_pairwise.py) as a further comparison source
        comps = comps + [json.loads(l) for l in open(ROOT / "results" / f"llm_pairwise_comps_{llm}.jsonl")]
    if buyer_comps_only:   # ablation: drop the press comparisons, keep everything else
        comps = [c for c in comps if c.get("source") != "expert"]
    keys = list(prods)
    price = {k: v["price"] for k, v in prods.items() if v.get("price")}
    # entity-level comps among kept products + groups (EDR uses groups; others drop them)
    ent = [c for c in comps if c["winner"] in prods and c["loser"] in prods]
    grp = [dict(c, winner=("group:" + c["winner"][6:]) if c["winner"].startswith("group:") else c["winner"],
                loser=("group:" + c["loser"][6:]) if c["loser"].startswith("group:") else c["loser"])
           for c in comps if (c["winner"] in prods or c["winner"].startswith("group:"))
           and (c["loser"] in prods or c["loser"].startswith("group:")) and c not in ent]
    print(f"products(>= {min_reviews} reviews)={len(keys)}  entity comps={len(ent)}  brand comps={len(grp)}  with price={len(price)}")
    B = bench()
    proxies = proxies_of(allp)
    T = SP.targets(proxies, SP.chip_scores())
    tpl_chip, n_chip = SP.write_chip_template(proxies) if not SNAPSHOT else (None, 0)
    print(f"spec proxies: {len(proxies)} models; targets per aspect: { {a: len(v) for a, v in T.items()} }; chip template: {n_chip} chips")
    brand = {k: prods[k]["brand"] for k in keys}
    gmap = {b: [k for k in ks if k in prods] for b, ks in groups.items()}
    fitkw = dict(price=price or None, brand=brand, groups=gmap)
    # γ: chosen on held-out comparisons only when there are enough usable ones (ranked aspect, two catalogue phones, not a
    # tie); otherwise averaged per aspect by Laplace evidence (Section 3.3 of the report; EDR-MS uses the same averaging).
    # "EDR, one γ" is the joint fit (shared phone effect μ) averaged over one γ for all aspects, reported alongside.
    use = usable_comparisons(ent + grp, keys, ASPECTS)
    gsel = {"usable": len(use), "by_aspect": {a: sum(1 for i in use if (ent + grp)[i]["aspect"] == a) for a in ASPECTS},
            "articles": len({(ent + grp)[i].get("url") for i in use}), "threshold": MIN_USABLE}
    if len(use) >= MIN_USABLE:
        edr_model, edr_gamma, _ = select_gamma(keys, ASPECTS, ent + grp, senti, **fitkw); edr_mode = "chosen by held-out comparisons"
        gsel.update(edr_model.gamma_selection)
    else:
        edr_model = edr_bma_per_aspect(keys, ASPECTS, ent + grp, senti, **fitkw)
        edr_gamma = edr_model.gamma_mean()
        edr_mode = f"averaged per aspect (Laplace evidence; {len(use)} usable comparisons < {MIN_USABLE})"
        gsel["gamma_posterior"] = edr_model.gamma_posterior()
    one_model = edr_joint_bma(keys, ASPECTS, ent + grp, senti, **fitkw)
    gsel["one_gamma_posterior"] = {str(k): round(v, 3) for k, v in one_model.post.items()}
    print("γ:", edr_mode, gsel)
    # EDR with the phone-line graph prior (src/phone_graph.py), λ averaged by Laplace evidence; γ as for EDR
    g_edges, g_line = PG.edges(prods)
    if len(use) >= MIN_USABLE:
        graph_model = edr_graph(keys, ASPECTS, ent + grp, senti, g_edges, **fitkw)
        graph_info = {"lam_posterior": {str(k): round(v, 3) for k, v in graph_model.lam_posterior.items()},
                      "gamma_by_lam": {str(k): v for k, v in graph_model.gamma.items()}}
    else:
        graph_model = edr_graph_bma_per_aspect(keys, ASPECTS, ent + grp, senti, g_edges, lam_grid=LAM_GRID, **fitkw)
        graph_info = {"lam_posterior": {a: {str(k): round(v, 3) for k, v in lp.items()} for a, lp in graph_model.lam_posterior.items()},
                      "gamma_mean": graph_model.gamma_mean()}
    graph_info["graph"] = PG.stats(prods, g_edges, g_line)
    print("EDR + graph prior:", graph_info)
    # multi-source EDR: expert-article aspect sentiment (src/expert_sentiment.py) as a second source anchored at γ = 0
    ex_p = ROOT / "data" / (f"expert_senti_{press}.json" if press else "expert_senti.json")
    expert = {}
    if ex_p.exists():
        for k, v in json.loads(ex_p.read_text()).items():
            p_, a_ = k.split("|")
            if p_ in prods:
                expert[(p_, a_)] = {"pos": v["pos"], "neg": v["neg"]}
    ms_raw = edr_bma_per_aspect(keys, ASPECTS, ent + grp, senti, extra_senti={"expert": expert}, anchor={"expert": 0.0}, **fitkw) if expert else None
    ms_model = edr_ms_gated_per_aspect(keys, ASPECTS, ent + grp, senti, {"expert": expert}, {"expert": 0.0}, **fitkw) if expert else None
    ms_summary = ms_model.summary() if ms_model else None
    if ms_summary:
        print("EDR-MS (ungated) γ posterior mean:", ms_raw.gamma_mean())
        print("press relevance:", {a: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for a, r in ms_model.relevance().items()})
    pooled = {k: {"pos": senti.get(k, {}).get("pos", 0) + expert.get(k, {}).get("pos", 0),
                  "neg": senti.get(k, {}).get("neg", 0) + expert.get(k, {}).get("neg", 0)} for k in set(senti) | set(expert)}
    rankings, evals, scores = {}, {}, {}
    for a in ASPECTS:
        nodes, W = build_matrix(ent, a, keys)
        res = {"sentiment": dict(zip(nodes, sentiment_prior(nodes, a, senti))),
               "PageRank": pagerank(nodes, W), "HITS": hits(nodes, W),
               "Bradley-Terry": bradley_terry(nodes, W),
               "pRank": prank(nodes, W, a, senti)}
        res["EDR"] = edr_model.quality(a)
        res["EDR, one γ"] = one_model.quality(a)
        res["EDR + graph"] = graph_model.quality(a)
        # Borda over the three evidence types, each ranking only the phones it has evidence on
        cov_b = {k: v for k, v in res["sentiment"].items() if (k, a) in senti}
        cov_c = {k: v for k, v in res["Bradley-Terry"].items() if any(k in (c["winner"], c["loser"]) for c in ent if c["aspect"] == a)}
        cov_x = {k: v for k, v in zip(nodes, sentiment_prior(nodes, a, expert)) if expert.get((k, a), {}).get("pos", 0) + expert.get((k, a), {}).get("neg", 0) > 0}
        res["Borda"] = borda([cov_b, cov_c, cov_x], keys)
        if ms_model:
            res["expert sentiment"] = dict(zip(nodes, sentiment_prior(nodes, a, expert)))
            res["pooled sentiment"] = dict(zip(nodes, sentiment_prior(nodes, a, pooled)))
            res["EDR-MS, ungated"] = ms_raw.quality(a)
            res["EDR-MS"] = ms_model.quality(a)
        scores[a] = res
        if price:
            res["price only"] = {k: price.get(k, np.nan) for k in keys}
        rankings[a] = {name: sorted(keys, key=lambda k: -np.nan_to_num(r[k], nan=-1e9)) for name, r in res.items()}
        evals[a] = {"edr": {"gamma": edr_gamma, "gamma_mode": edr_mode, "gamma_selection": gsel, "hedonic": {k: float(v) for k, v in edr_model.summary()["hedonic_coef"][a].items()}}}
        if ms_summary:
            evals[a]["edr_ms"] = {"gamma_posterior_mean_ungated": ms_raw.gamma_mean()[a], "gamma_posterior_ungated": ms_raw.gamma_posterior()[a],
                                  "press_relevance": ms_model.relevance()[a], "gamma_posterior_mean": ms_model.gamma_mean()[a],
                                  "expert_mentions": int(sum(v["pos"] + v["neg"] for (p_, a_), v in expert.items() if a_ == a)),
                                  "phones_with_expert": int(sum(1 for (p_, a_), v in expert.items() if a_ == a and v["pos"] + v["neg"] > 0))}
        proxy_msg = None
        if T.get(a):
            common = [k for k in keys if k in T[a]]
            if len(common) >= 8:
                evals[a]["proxy"] = {"target": {"BATTERY": "battery mAh", "SCREEN": "peak nits", "CAMERA": "main MP (weak)",
                                                "PERFORMANCE": "chip perf. rank"}[a], "n": len(common)}
                for name, r in res.items():
                    sub = {k: r[k] for k in common if np.isfinite(r.get(k, np.nan))}
                    rho_ = spearmanr([sub[k] for k in sub], [T[a][k] for k in sub]).statistic
                    lo, hi = bootstrap_ci(sub, T[a], B=1000)
                    evals[a]["proxy"][name] = {"spearman": round(float(rho_), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
                proxy_msg = (f"   proxy eval vs {evals[a]['proxy']['target']} (n={len(common)}): "
                             + str({n: v["spearman"] for n, v in evals[a]["proxy"].items() if isinstance(v, dict)}))
        if a in B:
            common = [k for k in keys if k in B[a]]
            for name, r in res.items():
                x = [r[k] for k in common]; y = [B[a][k] for k in common]
                if len(common) >= 5:
                    evals[a][name] = {"n": len(common), "spearman": float(spearmanr(x, y).statistic),
                                      "kendall": float(kendalltau(x, y).statistic)}
        ri = edr_model.rank_intervals(a)
        print(f"\n== {a}  (EDR γ={edr_gamma} [{edr_mode}], hedonic log-price coef={evals[a]['edr']['hedonic'].get('log_price')})")
        for k in rankings[a]["EDR"][:8]:
            print(f"   {allp[k]['name'][:34]:34s} rank90%={ri[k]} n_rev={allp[k]['n_reviews']:3d}  "
                  f"pos/neg={senti.get((k, a), {}).get('pos', 0)}/{senti.get((k, a), {}).get('neg', 0)}")
        if proxy_msg:
            print(proxy_msg)
    evals["_overall"] = overall(scores, T, keys)
    evals["_graph_prior"] = graph_info
    g_vs = overall(scores, T, keys, ref="EDR").get("EDR + graph")
    if g_vs:
        evals["_graph_prior"]["vs_EDR"] = {"diff": g_vs["diff_vs_EDR"], "ci95": g_vs["ci95"]}
    evals["_overall_extra"] = overall_extra(scores, T, keys)
    if evals["_overall"]:
        print("\nmean ρ over aspects, Δ vs sentiment [paired bootstrap 95% CI]:")
        for n, v in evals["_overall"].items():
            print(f"   {n:18s} {v['mean_spearman']:+.3f}  Δ={v['diff_vs_sentiment']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    # demo data (src/make_demo.py): scores, EDR rank intervals, proxies and comparison evidence. Quotes review/article text,
    # so it is written to data/ (git-ignored), not results/.
    def ev_row(c, status=None):
        kind = "brand" if str(c["winner"]).startswith("group:") or str(c["loser"]).startswith("group:") else "model"
        return {"winner": allp.get(c["winner"], {}).get("name", c["winner"]), "loser": allp.get(c["loser"], {}).get("name", c["loser"]),
                "type": c.get("type"), "kind": kind, "source": c.get("source") or "buyer",
                "status": status or ("used: tie (no direction)" if c.get("type") == "equal" else "used"),
                "text": c.get("evidence", "")[:240], "url": c.get("url")}
    demo = {"aspects": {}, "products": {k: {"name": allp[k]["name"], "brand": allp[k].get("brand"), "price": allp[k].get("price"),
                                            "n_reviews": allp[k]["n_reviews"]} for k in keys}}
    value = {a: edr_model.value_for_money(a) for a in ASPECTS}   # θ − ê: quality above what price and brand predict
    for a in ASPECTS:
        ri = edr_model.rank_intervals(a)
        vrank = {k: i + 1 for i, k in enumerate(sorted(keys, key=lambda k: -value[a][k]))}
        demo["aspects"][a] = {
            "gamma": edr_gamma.get(a) if isinstance(edr_gamma, dict) else edr_gamma, "proxy": (evals[a].get("proxy") or {}).get("target"),
            "rows": [{"key": k, "edr": float(scores[a]["EDR"][k]), "value": round(value[a][k], 3), "value_rank": vrank[k], "rank90": ri[k], "pos": senti.get((k, a), {}).get("pos", 0),
                      "neg": senti.get((k, a), {}).get("neg", 0), "proxy_value": T.get(a, {}).get(k),
                      "rank": {n: rankings[a][n].index(k) + 1 for n in rankings[a]}} for k in rankings[a]["EDR"]],
            "evidence": [dict(ev_row(c), aspect_used=a) for c in ent + grp if c["aspect"] == a]
                        + [dict(ev_row(c, "excluded: a side is not a fitted phone"), aspect_used=a) for c in comps
                           if c["aspect"] == a and c not in ent and c not in grp and (c["winner"] in prods or c["loser"] in prods)]}
    if SNAPSHOT:   # reproduction from the snapshot: evaluation only, written next to the original for comparison
        dump(ROOT / "results" / f"real_eval_snapshot{'_' + tag if tag else ''}.json", evals, indent=2)
        return
    if buyer_comps_only or tag or press or llm:   # ablations / robustness runs: evaluation only, demo and rankings untouched
        name = "_".join(x for x in (tag, "buyer_comps" if buyer_comps_only else "", f"press_{press}" if press else "",
                                    f"llm_{llm}" if llm else "") if x)
        dump(ROOT / "results" / f"real_eval_{name}.json", evals, indent=2)
        return
    dump(ROOT / "data" / "demo_data.json", demo, ensure_ascii=False)
    (ROOT / "results" / "real_rankings.json").write_text(json.dumps(
        {a: {n: [allp[k]["name"] for k in r] for n, r in v.items()} for a, v in rankings.items()}, ensure_ascii=False, indent=1))
    dump(ROOT / "results" / "real_eval.json", evals, indent=2)
    # second leaderboard: worth the money (θ − ê), not validated (no ground truth for value)
    (ROOT / "results" / "value_rankings.json").write_text(json.dumps(
        {a: [{"phone": allp[k]["name"], "value": round(value[a][k], 3), "quality_rank": rankings[a]["EDR"].index(k) + 1}
             for k in sorted(keys, key=lambda k: -value[a][k])] for a in ASPECTS}, ensure_ascii=False, indent=1))
    # benchmark template for the team
    tpl = ROOT / "data" / "benchmarks_template.csv"
    with open(tpl, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_key", "name", "n_reviews", "price_vnd"] + list(BENCH_COL.values()) + ["source_urls"])
        for k, v in sorted(allp.items(), key=lambda kv: -kv[1]["n_reviews"]):
            w.writerow([k, v["name"], v["n_reviews"], v.get("price") or ""] + [""] * len(BENCH_COL) + [""])
    print(f"\nwrote {tpl}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--min_reviews", type=int, default=10)
    ap.add_argument("--buyer_comps_only", action="store_true", help="ablation without press comparisons → results/real_eval_buyer_comps.json")
    ap.add_argument("--tag", default="", help="read data/real_graph_<tag>.json (pipeline_real.py --tag), write results/real_eval_<tag>.json")
    ap.add_argument("--press", default="", help="press labels variant: read data/expert_senti_<press>.json (expert_sentiment.py --tag)")
    ap.add_argument("--snapshot", action="store_true", help="read the text-free snapshot/ instead of the private crawl")
    ap.add_argument("--llm", default="", help="add LLM pairwise-judge comparisons results/llm_pairwise_comps_<variant>.jsonl")
    a_ = ap.parse_args()
    SNAPSHOT = a_.snapshot
    main(a_.min_reviews, a_.buyer_comps_only, a_.tag, a_.press, a_.llm)
