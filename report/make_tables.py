"""Generate LaTeX tables and number macros for the reports from results/ (so numbers are never copied by hand).

Writes report/tables/{absa,synthetic,real}.tex (complete tabular environments) and report/tables/numbers.tex
(\newcommand macros used in the text). Run from anywhere:  python report/make_tables.py
"""
import json
import sys
import math

import numpy as np

ASPECTS = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", Path(__file__).resolve().parent / "tables"


def f(x, d=3):
    """0.xxx with a leading zero; minus sign in math mode."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{abs(x):.{d}f}"
    return f"$-${s}" if x < 0 and float(s) != 0 else s


def signed(x, d=2):
    """+0.05 / $-$0.05 / 0.00 (no sign on values that round to zero)."""
    if abs(x) < 0.5 * 10 ** -d:
        return f"{0:.{d}f}"
    return f"{x:+.{d}f}".replace("+", "$+$").replace("-", "$-$")


def ci(lo, hi):
    """'[lo, hi]' with two decimals, or three when an endpoint is non-zero but rounds to 0.00 (so the sign stays visible)."""
    d = 3 if any(x is not None and x != 0 and abs(x) < 0.005 for x in (lo, hi)) else 2
    return f"[{f(lo, d)}, {f(hi, d)}]"


def load(p):
    p = RES / p
    return json.loads(p.read_text()) if p.exists() else None


def absa():
    base, ph = load("absa_baseline_summary.json"), load("absa_phobert-base-v2/metrics.json")
    asp = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]
    rows = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
            r"UIT-ViSFD test, micro-F1 & Detection & Aspect\#polarity & Battery & Camera & Perf. & Screen \\", r"\midrule"]
    names = {"multinomial_nb": "TF-IDF + multinomial NB", "linear_svm": "TF-IDF + linear SVM",
             "logreg": "TF-IDF + logistic regression"}
    for k, name in names.items():
        m = (base or {}).get("models", {}).get(k)
        if m:
            rows.append(f"{name} & {f(m['aspect_detection_microF1'])} & {f(m['aspect_polarity_microF1'])} & -- & -- & -- & -- \\\\")
    if ph:
        per = " & ".join(f(ph["per_aspect"][a]["pair_microF1"]) for a in asp)
        rows.append(rf"PhoBERT-base-v2, multi-task & \textbf{{{f(ph['aspect_detection_microF1'])}}} & "
                    rf"\textbf{{{f(ph['aspect_polarity_microF1'])}}} & {per} \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def absa_full():
    """Final-report ABSA table: classical baselines + all transformer runs (mean ± sd over seeds from suite_summary.csv)."""
    import csv
    base = load("absa_baseline_summary.json") or {}
    asp = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]
    rows = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
            r"UIT-ViSFD test, micro-F1 & Seeds & Detection & Aspect\#polarity & Battery & Camera & Perf. & Screen \\", r"\midrule"]
    names = {"multinomial_nb": "TF-IDF + multinomial NB", "linear_svm": "TF-IDF + linear SVM",
             "logreg": "TF-IDF + logistic regression"}
    for k, name in names.items():
        m = base.get("models", {}).get(k)
        if m:
            rows.append(f"{name} & -- & {f(m['aspect_detection_microF1'])} & {f(m['aspect_polarity_microF1'])} & -- & -- & -- & -- \\\\")
    rows.append(r"\midrule")
    p = RES / "suite_summary.csv"
    runs = list(csv.DictReader(open(p))) if p.exists() else []
    label = {"vinai/phobert-base-v2": "PhoBERT-base-v2", "vinai/phobert-large": "PhoBERT-large",
             "FacebookAI/xlm-roberta-base": "XLM-R-base", "FacebookAI/xlm-roberta-large": "XLM-R-large"}
    best = max((float(r["pair_microF1_mean"]) for r in runs), default=None)

    def c(r, key):
        m, sd = float(r[key + "_mean"]), r.get(key + "_std") or None
        txt = f(m)
        if key == "pair_microF1" and abs(m - best) < 5e-5:
            txt = rf"\textbf{{{txt}}}"
        return txt + (rf"{{\scriptsize$\pm${f(float(sd), 3)}}}" if sd else "")
    for r in sorted(runs, key=lambda r: (r["model"], -int(r.get("segment", 1)))):
        name = label.get(r["model"], r["model"])
        name = rf"\quad {name}, no word segmentation" if "phobert" in r["model"] and r.get("segment") == "0" else f"{name}, multi-task"
        rows.append(f"{name} & {r['n_seeds']} & {c(r, 'det_microF1')} & {c(r, 'pair_microF1')} & "
                    + " & ".join(c(r, a + '_pair') for a in asp) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def synthetic():
    """E1 table: mean ± sd over seeds; in each column the best mean (any row, ablations included) is bold."""
    e1 = load("synthetic/e1_main.json")["spearman"]
    G = ["0.0", "0.5", "0.8"]
    main = [("price only", "Price only"), ("sentiment only", "Sentiment only"), ("PageRank", "PageRank"), ("HITS", "HITS"),
            ("pRank [Zhang 2010]", "pRank"), ("Bradley-Terry", "Bradley--Terry (BT)"), ("BT + sentiment", "BT + sentiment"),
            ("EDR (ours)", "EDR (ours)")]
    abl = [("EDR: γ = 0", r"\quad $-$ $\gamma$ fixed at 0"), ("EDR: γ learned jointly", r"\quad $-$ $\gamma$ learned jointly"),
           ("EDR: no hedonic prior", r"\quad $-$ no hedonic prior")]
    keys = [k for k, _ in main + abl if k in e1[G[0]]]
    best = {g: max(e1[g][k][0] for k in keys) for g in G}

    def cell(k, g):
        m, sd = e1[g][k]
        txt = f(m)
        txt = rf"\textbf{{{txt}}}" if abs(m - best[g]) < 5e-4 else txt
        return txt + rf"{{\scriptsize$\pm${f(sd, 2)}}}"

    rows = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Ranker & $\gamma{=}0$ & $\gamma{=}0.5$ & $\gamma{=}0.8$ \\", r"\midrule"]
    rows += [f"{lab} & " + " & ".join(cell(k, g) for g in G) + r" \\" for k, lab in main if k in e1[G[0]]]
    rows.append(r"\midrule")
    rows += [f"{lab} & " + " & ".join(cell(k, g) for g in G) + r" \\" for k, lab in abl if k in e1[G[0]]]
    rows.append(r"\quad selected $\gamma$ & " + " & ".join(f(e1[g]["chosen γ"][0], 2) + rf"{{\scriptsize$\pm${f(e1[g]['chosen γ'][1], 2)}}}" for g in G) + r" \\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def multisource():
    """E4 table: Spearman ρ (mean ± sd, 10 seeds) for m ∈ {20, 300} comparisons × γ_b ∈ {0, .5, .8}; experts absolute (γ_x = 0),
    plus a row where the expert anchor is wrong (γ_x = 0.3). Bold: best mean per column (misspecified row excluded)."""
    r = load("synthetic/e4_multisource.json")
    if not r:
        return "% e4 missing"
    G, Ms = ["0.0", "0.5", "0.8"], ["20", "300"]
    rows_def = [("price only", "Price only"), ("buyer sentiment", "Buyer sentiment"), ("expert sentiment", "Expert sentiment"),
                ("pooled sentiment", "Pooled sentiment (buyers + experts)"), ("pRank", "pRank"),
                ("EDR, γ by held-out comparisons", "EDR, buyers only"), ("EDR-MS, γ averaged (BMA)", r"\textbf{EDR-MS} (ours)")]
    abl = [("EDR-MS, γ joint MAP", r"\quad $-$ $\gamma$ joint MAP instead of averaging"), ("EDR-MS, γ = 0", r"\quad $-$ $\gamma$ fixed at 0"),
           ("EDR-MS, relevance-gated", r"\quad $+$ relevance gate, per aspect")]
    cell = lambda m, g, x="0.0": r["grid"][f"gb={g}|m={m}|gx={x}"]
    abl = [(k, lab) for k, lab in abl if k in cell("20", "0.0")]
    best = {(m, g): max(cell(m, g)[k][0] for k, _ in rows_def + abl) for m in Ms for g in G}

    def fmt(m, g, k, x="0.0", bold=True):
        mu, sd = cell(m, g, x)[k]
        t = f(mu)
        t = rf"\textbf{{{t}}}" if bold and abs(mu - best[(m, g)]) < 5e-4 else t
        return t + rf"{{\scriptsize$\pm${f(sd, 2)}}}"
    out = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{20 comparisons / aspect} & \multicolumn{3}{c}{300 comparisons / aspect} \\",
           r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
           r"Ranker & $\gamma_b{=}0$ & $0.5$ & $0.8$ & $\gamma_b{=}0$ & $0.5$ & $0.8$ \\", r"\midrule"]
    for k, lab in rows_def + abl:
        out.append(f"{lab} & " + " & ".join(fmt(m, g, k) for m in Ms for g in G) + r" \\")
    out.append(r"\quad expert anchor wrong ($\gamma_x{=}0.3$) & " +
               " & ".join(fmt(m, g, "EDR-MS, γ averaged (BMA)", "0.3", bold=False) for m in Ms for g in G) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def multisource_inf():
    """E4c: expert source informativeness α_x ∈ {0, .5, 1.5} at γ_b ∈ {0, .8}, 20 comparisons per aspect."""
    r = (load("synthetic/e4_multisource.json") or {}).get("informativeness")
    if not r:
        return "% e4c missing"
    cols = [("EDR, γ averaged (BMA)", "EDR, buyers"), ("pooled sentiment", "Pooled"), ("EDR-MS, γ averaged (BMA)", "EDR-MS"),
            ("EDR-MS, relevance-gated", "EDR-MS + gate"), ("_w_rel", "gate weight $w$")]
    out = [r"\begin{tabular}{@{}cc" + "c" * len(cols) + "@{}}", r"\toprule",
           r"$\gamma_b$ & expert signal $\alpha_x$ & " + " & ".join(c for _, c in cols) + r" \\", r"\midrule"]
    for gb in ("0.0", "0.8"):
        for ax in ("0.0", "0.5", "1.5"):
            c = r[f"gb={gb}|ax={ax}"]
            best = max(c[k][0] for k, _ in cols[:-1])
            cells = []
            for k, _ in cols:
                t = f(c[k][0], 2)
                cells.append(rf"\textbf{{{t}}}" if k != "_w_rel" and abs(c[k][0] - best) < 5e-3 else t)
            out.append(f"{f(float(gb), 1)} & {f(float(ax), 1)} {'(noise)' if ax == '0.0' else ''} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def real(keep=None, ci_cols=("sentiment", "EDR", "EDR-MS")):
    """Real-data table; keep: subset of ranker keys (the reorganised report shows a slimmer table)."""
    ev = load("real_eval.json") or {}
    proxy_name = {"BATTERY": "Battery & mAh", "SCREEN": "Screen & peak nits", "CAMERA": "Camera & main MP",
                  "PERFORMANCE": "Performance & chip rank"}
    cols = [("price only", "Price only"), ("sentiment", "Sentiment"), ("pRank", "pRank"), ("pooled sentiment", "Pooled"),
            ("EDR, one γ", "EDR, one $\\gamma$"), ("EDR", "EDR"), ("EDR + graph", "EDR + graph"), ("EDR-MS", "EDR-MS")]
    cols = [(k, c) for k, c in cols if any(k in ((ev.get(a) or {}).get("proxy") or {}) for a in ev) and (keep is None or k in keep)]
    rows = [r"\begin{tabular}{@{}ll" + "c" * len(cols) + "@{}}", r"\toprule", "Aspect & Proxy ($n$) & " + " & ".join(c for _, c in cols) + r" \\",
            r"\midrule"]
    for a in ["BATTERY", "SCREEN", "CAMERA", "PERFORMANCE"]:
        p = (ev.get(a) or {}).get("proxy")
        if not isinstance(p, dict) or "n" not in p:
            continue
        cells = []
        for k, _ in cols:
            x = p.get(k) or {}
            lo, hi = (x.get("ci95") or [None, None])
            show_ci = k in ci_cols
            cells.append(f"{f(x.get('spearman'), 2)}" + (f" {{\\tiny[{f(lo, 2)}, {f(hi, 2)}]}}" if show_ci else ""))
        asp, prox = proxy_name[a].split(" & ")
        rows.append(f"{asp} & {prox} ({p['n']}) & " + " & ".join(cells) + r" \\")
    ov = ev.get("_overall") or {}
    if ov:   # mean over aspects; brackets: paired-bootstrap 95% CI of the difference to sentiment ranking
        cells, cis = [], []
        for k, _ in cols:
            x = ov.get(k)
            if not x:
                cells.append("--"); cis.append(""); continue
            cells.append(f(x['mean_spearman'], 2))
            cis.append("" if k == "sentiment" else f"{{\\tiny{ci(*x['ci95'])}}}")
        rows += [r"\midrule", r"\multicolumn{2}{@{}l}{Mean over aspects} & " + " & ".join(cells) + r" \\",
                 r"\multicolumn{2}{@{}l}{\quad {\tiny gain over sentiment, 95\% CI}} & " + " & ".join(cis) + r" \\"]
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def ordinal(k):
    """1st, 2nd, 3rd, 4th, 11th, 22nd."""
    suf = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suf}"


def pretty_phone(n):
    """'xiaomi redmi note 15 pro 5g' -> 'Xiaomi Redmi Note 15 Pro 5G'."""
    w = [x.upper() if x in ("5g", "4g", "fe") else ("iPhone" if x == "iphone" else x[:1].upper() + x[1:]) for x in n.split()]
    return " ".join(w)


def camera_case_rows(k=6):
    """Phones whose camera rank moves most between sentiment ranking and EDR (results/real_rankings.json + snapshot)."""
    rk = load("real_rankings.json") or {}
    gp = ROOT / "snapshot" / "real_graph.json"
    if "CAMERA" not in rk or not gp.exists():
        return []
    g = json.loads(gp.read_text())
    by_name = {v["name"]: (pid, v) for pid, v in g["products"].items()}
    sent, edr = rk["CAMERA"]["sentiment"], rk["CAMERA"]["EDR"]
    rows = []
    for n in edr:
        pid, v = by_name[n]
        c = g["senti"].get(f"{pid}|CAMERA", {})
        rows.append(dict(name=pretty_phone(n), price=v["price"] / 1e6, pos=c.get("pos", 0), neg=c.get("neg", 0),
                         mp=v["proxies"].get("main_camera_mp"), r_sent=sent.index(n) + 1, r_edr=edr.index(n) + 1, n=len(edr)))
    rows.sort(key=lambda r: (-abs(r["r_sent"] - r["r_edr"]), r["r_edr"]))
    return rows[:k]


def case_camera():
    rows = camera_case_rows()
    if not rows:
        return "% real_rankings.json or snapshot missing"
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Phone & Price (M VND) & Camera mentions (+/$-$) & Main camera (MP) & Rank, sentiment & Rank, EDR \\", r"\midrule"]
    for r in rows:
        mp = "--" if r["mp"] is None else f"{r['mp']:.0f}"
        L.append(f"{r['name']} & {r['price']:.1f} & {r['pos']}/{r['neg']} & {mp} & {r['r_sent']} & {r['r_edr']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def press_ablation():
    """Controlled test of the press comparisons (experiments/press_ablation.py): each row fixes the fitting procedure."""
    r = load("press_ablation.json")
    if not r:
        return "% press_ablation.json missing"
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r"Fitting procedure (held fixed in a row) & Buyer comparisons only & Buyer + press comparisons & Difference, 95\% CI \\", r"\midrule"]
    for name, x in r["rows"].items():
        lab = name.replace("γ", "$\\gamma$")
        d = f"{signed(x['diff'])} {ci(*x['ci95'])}"
        L.append(f"{lab} & {f(x['buyer only'], 2)} & {f(x['buyer + press'], 2)} & {d} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def llm_pairwise():
    """LLM pairwise judge (experiments/llm_pairwise_ablation.py, src/llm_pairwise.py): per prompt variant, the comparisons
    it yields and what they do to EDR with γ averaged per aspect (procedure held fixed)."""
    r, st = load("llm_pairwise_ablation.json"), load("llm_pairwise_stats.json")
    if not r or not st:
        return "% llm_pairwise_ablation.json missing"
    names = {"zero": "Zero-shot", "few": "Few-shot", "cot": "Three-hop", "named": "Three-hop, names kept"}
    L = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r"Prompt & Comparisons & Orders disagree & $\varepsilon$ & EDR mean $\rho$ & Difference, 95\% CI \\", r"\midrule",
         f"None (current comparisons) & -- & -- & -- & {f(r['rows']['cot']['without'], 2)} & -- \\\\"]
    for v in ("zero", "few", "cot", "named"):
        x, s_ = r["rows"].get(v), st["variants"].get(v)
        if not x:
            continue
        L.append(f"{names[v]} & {s_['comparisons']} & {f(s_['position_inconsistency'], 2)} & {f(s_['eps'], 2)} & "
                 f"{f(x['with'], 2)} & {signed(x['diff'])} {ci(*x['ci95'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def extraction():
    """Comparative extraction without gold labels: agreement with the Qwen2.5-14B reference (buyer / press sentences) and
    Dawid–Skene direction-error ε (results/extractor_agreement.json, extractor_ds*.json)."""
    ag, ds4, ds3 = load("extractor_agreement.json"), load("extractor_ds.json"), load("extractor_ds_no14b.json")
    if not ag:
        return "% extractor_agreement.json missing"
    names = {"rules": "Rules", "3B": "Qwen2.5-3B", "7B": "Qwen2.5-7B", "14B": "Qwen2.5-14B"}
    out = [r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
           r" & \multicolumn{4}{c}{Buyer reviews (vs.\ 14B)} & \multicolumn{4}{c}{Press (vs.\ 14B)} & \multicolumn{2}{c}{Dawid--Skene $\varepsilon$} \\",
           r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(l){10-11}",
           r"Extractor & sent.\ F1 & pair F1 & strict F1 & $\varepsilon$ & sent.\ F1 & pair F1 & strict F1 & $\varepsilon$ & 3 extr. & 4 extr. \\", r"\midrule"]
    for k in ["rules", "3B", "7B", "14B"]:
        a = ag["systems"].get(k)
        cells = [names[k]]
        for part in ("buyer", "expert"):
            x = (a or {}).get(part)
            if k == "14B":
                cells += ["\\textit{ref.}", "--", "--", "--"]
            elif x:
                cells += [f(x["sentence_F1"], 2), f(x["pair_F1"], 2), f(x["strict_F1"], 2), f(x["epsilon"], 2) if x["epsilon"] is not None else "--"]
            else:
                cells += ["--"] * 4
        cells.append(f((ds3 or {}).get("per_extractor", {}).get(k, {}).get("epsilon"), 2) if k in (ds3 or {}).get("per_extractor", {}) else "--")
        cells.append(f((ds4 or {}).get("per_extractor", {}).get(k, {}).get("epsilon"), 2) if k in (ds4 or {}).get("per_extractor", {}) else "--")
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def findings():
    """Price-relativity GLM and buyer vs. press positivity (results/price_relativity.json)."""
    r = load("price_relativity.json")
    if not r:
        return "% price_relativity.json missing"
    names = {"BATTERY": "Battery", "CAMERA": "Camera", "PERFORMANCE": "Performance", "SCREEN": "Screen", "DESIGN": "Design", "POOLED": "Pooled"}
    star = lambda p: "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")
    L = [r"\begin{tabular}{lrrrrcc}", r"\toprule",
         r" & \multicolumn{4}{c}{Buyer sentiment GLM} & \multicolumn{2}{c}{Positive share, same phones} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}",
         r"Aspect & phones & corr & spec & log price & buyers & press \\", r"\midrule"]
    for a in ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN", "DESIGN", "POOLED"]:
        g = r["glm"].get(a); po = r["positivity"].get(a) or {}
        if not g and not po.get("expert_same_phones"):
            continue   # e.g. DESIGN: no spec proxy and no press label
        cells = [names[a]]
        if g:
            cells += [str(g["n_phones"]), f(g.get("corr_spec_price"), 2) if "corr_spec_price" in g else "--",
                      f"{g['spec'][0]:+.2f}{star(g['spec'][2])}", f"{g['log_price'][0]:+.2f}{star(g['log_price'][2])}"]
        else:
            cells += ["--"] * 4
        b, x = po.get("buyer_same_phones"), po.get("expert_same_phones")
        cells += [f"{f(b['share'], 2)} ({b['phones']})" if b else "--", f(x["share"], 2) if x else "--"]
        L.append(" & ".join(cells).replace("+", "$+$").replace("-0.", "$-$0.").replace("-1.", "$-$1.") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def numbers():
    """Macros for numbers quoted in the text."""
    m = {}
    st = load("real_pipeline_stats.json") or {}
    src = st.get("reviews_by_source", {})
    m["NReviews"] = f"{st.get('reviews', 0):,}".replace(",", "{,}")
    m["NReviewsTGDD"] = f"{src.get('tgdd', 0):,}".replace(",", "{,}")
    m["NReviewsCPS"] = f"{src.get('cellphones', 0):,}".replace(",", "{,}")
    m["NProducts"] = str(st.get("products", 0))
    m["NLinkedComps"] = str(st.get("linked_comparisons", 0))
    m["NExpertEdges"] = str(st.get("expert_llm_comparisons", 0))
    if st.get("expert_candidates") is None:   # tracked in results/, so a clean checkout reproduces the number
        sys.exit("results/real_pipeline_stats.json has no expert_candidates count: rerun src/pipeline_real.py")
    m["NExpertCandidates"] = str(st["expert_candidates"])
    sp, cl = load("opinion_spam.json"), load("real_eval_clean.json")
    if sp:
        m["NSpam"] = str(sp["flagged"])
        m["NSpamCPS"] = str(sp["flagged_by_source"].get("cellphones", 0))
        m["NSpamBurstDays"] = str(sp["burst_days"])
        m["NCPSUnverified"] = str(sp["cps_unverified"])
        po = sp["positive_aspect_opinion_share"]
        m["PosUnverified"], m["PosVerified"] = f"{po['cps_unverified'][0]:.2f}", f"{po['cps_verified'][0]:.2f}"
        d, (lo, hi) = po["unverified_minus_verified"]
        m["PosUnverDiff"] = f"{d:+.2f} [{lo:.2f}, {hi:.2f}]".replace("+", "$+$")
        top = sp["star_ranking"]["largest_shifts"][0]
        m["SpamShiftPhone"] = top["product"].title().replace("5G", "5G")
        m["SpamShiftFrom"], m["SpamShiftTo"] = str(top["rank_before"]), str(top["rank_after"])
        m["SpamStarPhones"] = str(sp["star_ranking"]["phones"]); m["SpamStarMoved"] = str(sp["star_ranking"]["moved"])
    if cl and (load("real_eval.json") or {}).get("_overall"):
        full = load("real_eval.json")["_overall"]
        shifts = {n: abs(cl['_overall'][n]['mean_spearman'] - full[n]['mean_spearman']) for n in full if n in cl['_overall']}
        m["SpamMaxShiftRho"] = f"{max(shifts.values()):.2f}"
        m["SpamMaxShiftRanker"] = max(shifts, key=shifts.get).replace("γ", "$\\gamma$")
        g_cl = cl["_overall"].get("EDR + graph")
        if g_cl:
            m["GraphCleanRho"] = f(g_cl["mean_spearman"], 2)
            m["GraphCleanCI"] = ci(*g_cl["ci95"])
            m["GraphCleanVsEDR"] = (f"{cl['_graph_prior']['vs_EDR']['diff']:+.2f} ".replace("+", "$+$") + ci(*cl["_graph_prior"]["vs_EDR"]["ci95"]))
    e2 = load("synthetic/e2_breakeven.json")
    if e2:
        edr, price = e2["series"]["EDR (ours)"][0], e2["series"]["price only"][0]
        m["MarginLow"] = f(edr[0] - price[0], 2)
        m["MarginHigh"] = f(edr[-1] - price[-1], 2)
    e1 = load("synthetic/e1_main.json")
    if e1:
        sp = e1["spearman"]
        m["pRankGzero"] = f(sp["0.0"]["pRank [Zhang 2010]"][0], 2)
        m["pRankGhigh"] = f(sp["0.8"]["pRank [Zhang 2010]"][0], 2)
        m["ECE"] = f(e1.get("ece_gamma0.8"), 2)
    ev = load("real_eval.json") or {}
    gp = ev.get("_graph_prior") or {}
    if gp:
        g = gp["graph"]
        m["GraphEdges"], m["GraphLines"], m["GraphIsolated"] = str(g["edges"]), str(g["lines_with_2plus"]), str(g["isolated"])
        lp = gp["lam_posterior"]
        if lp and isinstance(next(iter(lp.values())), dict):   # per aspect: average the λ weights over aspects
            lams = next(iter(lp.values())).keys()
            lp = {l: sum(v[l] for v in lp.values()) / len(lp) for l in lams}
        m["GraphLamTop"] = max(lp, key=lp.get).rstrip("0").rstrip(".")
        m["GraphLamTopW"] = f(lp[max(lp, key=lp.get)], 2)
        m["GraphRho"] = f(ev["_overall"]["EDR + graph"]["mean_spearman"], 2)
        m["GraphVsEDR"] = f"{gp['vs_EDR']['diff']:+.2f} ".replace("+", "$+$").replace("-", "$-$") + ci(*gp["vs_EDR"]["ci95"])
        m["BordaRho"] = f(ev["_overall"]["Borda"]["mean_spearman"], 2)
        nd = ev.get("_overall_extra") or {}
        for n, k in [("sentiment", "Sent"), ("pRank", "pRank"), ("EDR", "EDR"), ("EDR + graph", "Graph"), ("Borda", "Borda"),
                     ("price only", "Price"), ("EDR-MS", "MS")]:
            if n in nd:
                m["Ndcg" + k] = f(nd[n]["ndcg@5"], 2)
    bc = load("real_eval_buyer_comps.json") or {}
    if (bc.get("_graph_prior") or {}).get("vs_EDR"):
        m["GraphBuyerVsEDR"] = f"{bc['_graph_prior']['vs_EDR']['diff']:+.2f}".replace("+", "$+$")
    gs = load("graph_prior.json") or {}
    if gs:
        bf = gs["by_fraction"]
        m["GraphSparseZeroEDR"], m["GraphSparseZeroG"] = f(bf["0.0"]["EDR"]["mean"], 2), f(bf["0.0"]["EDR + graph"]["mean"], 2)
        m["GraphSparseZeroPrice"] = f(bf["0.0"]["price only"]["mean"], 2)
        diffs = [bf[x]["graph_minus_edr"]["mean"] for x in bf]
        m["GraphSparseMinDiff"], m["GraphSparseMaxDiff"] = f(min(diffs), 2), f(max(diffs), 2)
        sh = [bf[x]["graph_minus_edr"]["share_reps_better"] for x in bf]
        m["GraphSparseMinShare"], m["GraphSparseMaxShare"] = str(round(100 * min(sh))), str(round(100 * max(sh)))
        mid = [x for x in bf if 0 < float(x) < 1]   # partly thinned phones (some reviews kept)
        m["GraphSparseMidMinDiff"] = f(min(bf[x]["graph_minus_edr"]["mean"] for x in mid), 2)
        m["GraphSparseMidMaxDiff"] = f(max(bf[x]["graph_minus_edr"]["mean"] for x in mid), 2)
        m["GraphSparseMidMinShare"] = str(round(100 * min(bf[x]["graph_minus_edr"]["share_reps_better"] for x in mid)))
        m["GraphSparseMidMaxShare"] = str(round(100 * max(bf[x]["graph_minus_edr"]["share_reps_better"] for x in mid)))
        m["GraphSparseZeroShare"] = str(round(100 * bf["0.0"]["graph_minus_edr"]["share_reps_better"]))
        m["GraphSparseReps"] = str(gs["setup"]["reps"])
        m["GraphSparseTenthEDR"], m["GraphSparseTenthSent"] = f(bf["0.1"]["EDR"]["mean"], 2), f(bf["0.1"]["sentiment"]["mean"], 2)
        m["GraphSparseTenthG"] = f(bf["0.1"]["EDR + graph"]["mean"], 2)
    for a, key in [("BATTERY", "RealPriceBattery"), ("CAMERA", "RealPriceCamera")]:
        m[key] = f(((ev.get(a) or {}).get("proxy") or {}).get("price only", {}).get("spearman"), 2)
    m["RealSentScreen"] = f(((ev.get("SCREEN") or {}).get("proxy") or {}).get("sentiment", {}).get("spearman"), 2)
    for a, key in [("BATTERY", "RealPriceBatteryCI"), ("CAMERA", "RealPriceCameraCI")]:
        lo, hi = ((ev.get(a) or {}).get("proxy") or {}).get("price only", {}).get("ci95", [None, None])
        m[key] = f"[{f(lo, 2)}, {f(hi, 2)}]"
    es = load("expert_senti_stats.json") or {}
    na = es.get("articles", {})
    m["NExpertArticles"] = f"{sum(na.values()):,}".replace(",", "{,}")
    m["NExpertArticlesVNE"] = str(na.get("vnexpress", 0))
    m["NExpertArticlesGenK"] = str(na.get("genk", 0))
    m["NExpertSents"] = f"{es.get('attributed_sentences', 0):,}".replace(",", "{,}")
    m["NExpertPhones"] = str(es.get("phones_with_expert_sentences", 0))
    nc = es.get("crawled_articles", {})
    m["NVnECrawled"], m["NGenKCrawled"] = str(nc.get("vnexpress", 0)), str(nc.get("genk", 0))
    ov = ev.get("_overall") or {}
    for n, k in [("sentiment", "Sent"), ("pRank", "pRank"), ("EDR", "EDR"), ("EDR + graph", "Graph"), ("EDR-MS", "MS"),
                 ("EDR-MS, ungated", "MSUngated"), ("expert sentiment", "Expert"), ("pooled sentiment", "Pooled"),
                 ("price only", "Price"), ("Borda", "BordaMean"), ("PageRank", "PageRank"), ("EDR, one γ", "One")]:
        if n in ov:
            m["Rho" + k] = f(ov[n]["mean_spearman"], 2)
            m["Rho" + k + "Diff"] = f"{ov[n]['diff_vs_sentiment']:+.2f}".replace("+", "$+$").replace("-", "$-$")
            m["Rho" + k + "CI"] = ci(*ov[n]["ci95"])
    gs = ((ev.get("BATTERY") or {}).get("edr") or {}).get("gamma_selection") or {}
    if gs:
        m["GammaUsable"], m["GammaArticles"], m["GammaThreshold"] = str(gs["usable"]), str(gs["articles"]), str(gs["threshold"])
        m["GammaUsableScreen"] = str(gs["by_aspect"]["SCREEN"]); m["GammaUsableCamera"] = str(gs["by_aspect"]["CAMERA"])
        m["GammaUsablePerf"] = str(gs["by_aspect"]["PERFORMANCE"]); m["GammaUsableBattery"] = str(gs["by_aspect"]["BATTERY"])
        gp = gs.get("one_gamma_posterior") or {}
        if gp:
            m["GammaPostZero"] = f(gp.get("0.0"), 2)
        gm = {a: v for a, v in (((ev.get("BATTERY") or {}).get("edr") or {}).get("gamma") or {}).items()} if isinstance(((ev.get("BATTERY") or {}).get("edr") or {}).get("gamma"), dict) else {}
        if gm:
            m["GammaMeanMin"], m["GammaMeanMax"] = f(min(gm.values()), 2), f(max(gm.values()), 2)
    st_ = load("real_pipeline_stats.json") or {}
    ks = st_.get("edge_kinds_by_source", {})
    m["NBuyerComps"] = str(st_.get("linked_comparisons", 0) - st_.get("expert_llm_comparisons", 0))
    m["NEdgesCatCatPress"], m["NEdgesCatCatBuyer"] = str(ks.get("expert:cat-cat", 0)), str(ks.get("buyer:cat-cat", 0))
    ms_g = {a: ((ev.get(a) or {}).get("edr_ms") or {}) for a in ("BATTERY", "CAMERA", "PERFORMANCE", "SCREEN")}
    for a, k in [("BATTERY", "Bat"), ("CAMERA", "Cam"), ("PERFORMANCE", "Perf"), ("SCREEN", "Scr")]:
        x = ms_g[a]
        if x:
            m["MSw" + k] = f(x["press_relevance"]["weight"], 2)
            m["MSGamma" + k] = f(x["gamma_posterior_mean"], 2)
            m["MSPhones" + k] = str(x["phones_with_expert"])
    for a, k in [("BATTERY", "Bat"), ("CAMERA", "Cam"), ("PERFORMANCE", "Perf"), ("SCREEN", "Scr")]:
        px = (ev.get(a) or {}).get("proxy") or {}
        for n, kk in [("sentiment", "Sent"), ("EDR", "EDR"), ("EDR-MS", "MS"), ("price only", "Price"), ("expert sentiment", "Expert")]:
            if n in px:
                m[f"Asp{kk}{k}"] = f(px[n]["spearman"], 2)
        if "n" in px:
            m["NProxy" + k] = str(px["n"])
    bcx = (load("real_eval_buyer_comps.json") or {}).get("_overall") or {}
    if "EDR-MS" in bcx:
        m["BuyerMSRho"], m["BuyerMSCI"] = f(bcx["EDR-MS"]["mean_spearman"], 2), ci(*bcx["EDR-MS"]["ci95"])
        m["BuyerEDRRho"] = f(bcx["EDR"]["mean_spearman"], 2)
    ab = load("press_ablation.json") or {}
    if ab:
        m["NFitted"] = str(ab["phones"])
        rr = ab["rows"]
        j = rr.get("joint, γ averaged by evidence")
        if j:
            m["AblJointDiff"] = f"{signed(j['diff'])} {ci(*j['ci95'])}"
        fx = {k: v for k, v in rr.items() if k.startswith("joint, fixed")}
        if fx:
            best = max(fx, key=lambda k: fx[k]["buyer + press"])
            m["AblBestFixedGamma"] = best.split("= ")[1]
            m["AblBestFixedRho"] = f(fx[best]["buyer + press"], 2)
            m["AblFixedMin"] = f(min(v["buyer + press"] for v in fx.values()), 2)
            m["AblFixedMax"] = f(max(v["buyer + press"] for v in fx.values()), 2)
            m["AblFixedDiffMin"] = f(min(v["diff"] for v in fx.values()), 2)
            m["AblFixedDiffMax"] = f(max(v["diff"] for v in fx.values()), 2)
        pa = rr.get("per-aspect, γ averaged by evidence")
        if pa:
            m["AblPerAspectBuyer"], m["AblPerAspectFull"] = f(pa["buyer only"], 2), f(pa["buyer + press"], 2)
    pe = load("press_label_eval.json") or {}
    if pe.get("systems"):
        for name, k in [("one-step few-shot", "Few"), ("one-step zero-shot", "Zero"), ("three-hop (THOR)", "Thor")]:
            s = pe["systems"].get(name)
            if not s:
                continue
            m["PressFOne" + k] = f(s["f1"], 2)
            m["PressFOne" + k + "CI"] = f"[{f(s['f1_ci'][0], 2)}, {f(s['f1_ci'][1], 2)}]"
            m["PressPrec" + k], m["PressRec" + k] = f(s["precision"], 2), f(s["recall"], 2)
            m["PressEmptyAcc" + k] = f(s["opinion_decision_acc_stratum_empty"], 2)
        d = pe.get("thor_minus_fewshot_f1")
        if d:
            m["PressThorDiff"] = f"{d['diff']:+.2f} [{f(d['ci'][0], 2)}, {f(d['ci'][1], 2)}]".replace("+", "$+$")
        m["PressEvalN"], m["PressEvalOpinions"] = str(pe["n_labelled"]), str(pe["gold_opinion_sentences"])
    et = load("real_eval_press_thor.json") or {}
    if et.get("_overall"):
        o = et["_overall"]
        # press-only ranking: mean over the aspects where both press sources give a defined rho
        rr = lambda e, a: ((e.get(a) or {}).get("proxy") or {}).get("expert sentiment", {}).get("spearman")
        both = [a for a in ASPECTS if all(isinstance(rr(e, a), (int, float)) and np.isfinite(rr(e, a)) for e in (ev, et))]
        m["ThorExpertRho"] = f(np.mean([rr(et, a) for a in both]), 2)
        m["ExpertRhoShared"] = f(np.mean([rr(ev, a) for a in both]), 2)
        m["ThorExpertAspects"] = {3: "three", 4: "four", 2: "two"}.get(len(both), str(len(both)))
        m["ThorMSUngatedRho"] = f(o["EDR-MS, ungated"]["mean_spearman"], 2)
        m["ThorMSRho"] = f(o["EDR-MS"]["mean_spearman"], 2)
        m["ThorCameraW"] = f(et["CAMERA"]["edr_ms"]["press_relevance"]["weight"], 2)
    if ev.get("_overall"):
        m["ExpertRho"] = f(ev["_overall"]["expert sentiment"]["mean_spearman"], 2)
    la, lst, lse = load("llm_pairwise_ablation.json") or {}, load("llm_pairwise_stats.json") or {}, load("llm_pairwise_sensitivity.json") or {}
    if la.get("rows", {}).get("cot") and lst:
        c = la["rows"]["cot"]
        m["LlmPairs"] = str(lst["pairs"])
        m["LlmCotComps"], m["LlmUsable"] = str(lst["variants"]["cot"]["comparisons"]), str(c["usable_for_gamma"])
        m["LlmWithout"], m["LlmWith"] = f(c["without"], 2), f(c["with"], 2)
        m["LlmDiffCI"] = f"{signed(c['diff'])} {ci(*c['ci95'])}"
        m["LlmIncons"] = f(max(v["position_inconsistency"] for v in lst["variants"].values()), 2)
        m["LlmDSAccMin"] = f(min(lst["ds_accuracy"].values()), 2)
        m["LlmPointScored"], m["LlmPointTotal"] = str(lst["pointwise_scored"]), str(lst["pointwise_total"])
        if c.get("heldout_gamma"):
            m["LlmHeldoutGamma"] = f(c["heldout_gamma"]["gamma"], 2)
            m["LlmHeldoutRho"] = f(c["heldout_gamma"]["with"], 2)
            m["LlmHeldoutCI"] = f"{signed(c['heldout_gamma']['diff'])} {ci(*c['heldout_gamma']['ci95'])}"
        gw = c.get("gamma_mean_with") or {}
        m["LlmGammaScr"], m["LlmGammaCam"] = f(gw.get("SCREEN"), 2), f(gw.get("CAMERA"), 2)
        lp = c.get("llm_only_per_aspect", {}).get("PERFORMANCE", {})
        if lp.get("LLM pairwise (BT)"):
            m["LlmPerfBT"], m["LlmPerfBTn"] = f(lp["LLM pairwise (BT)"]["rho"], 2), str(lp["LLM pairwise (BT)"]["n"])
    if lse:
        ag = lse["agreement_with_proxy"]
        m["LlmAgreeCot"], m["LlmAgreeCotN"] = str(round(100 * ag["cot"]["llm_winner_has_higher_proxy"])), str(ag["cot"]["n"])
        m["LlmAgreeMin"] = str(round(100 * min(ag[v]["llm_winner_has_higher_proxy"] for v in ("zero", "few", "cot"))))
        m["LlmAgreeMax"] = str(round(100 * max(ag[v]["llm_winner_has_higher_proxy"] for v in ("zero", "few", "cot"))))
        m["LlmAgreeNamed"] = str(round(100 * ag["named"]["llm_winner_has_higher_proxy"]))
        e4 = lse["fixed_eps"]["0.4"]
        m["LlmEpsFourDiffCI"] = f"{signed(e4['diff'])} {ci(*e4['ci95'])}"
    ts = load("expert_senti_stats_thor.json") or {}
    if ts:
        m["ThorMentions"] = f"{sum(ts['mentions_by_aspect'].values()):,}".replace(",", "{,}")
        m["OneStepMentions"] = f"{sum(es['mentions_by_aspect'].values()):,}".replace(",", "{,}")
    pr = load("price_relativity.json") or {}
    gl, po = pr.get("glm", {}), pr.get("positivity", {})
    if "PERFORMANCE" in gl:
        m["PerfPriceCoef"] = f"{gl['PERFORMANCE']['log_price'][0]:.2f}".replace("-", "$-$")
        m["PerfPriceAbs"] = f(abs(gl["PERFORMANCE"]["log_price"][0]), 1)
        m["PerfSpecPriceCorr"] = f(gl["PERFORMANCE"]["corr_spec_price"], 2)
    if "SCREEN" in gl:
        m["NScreenGLM"] = str(gl["SCREEN"]["n_phones"])
    for a, k in [("BATTERY", "Bat"), ("PERFORMANCE", "Perf")]:
        b, x = (po.get(a) or {}).get("buyer_same_phones"), (po.get(a) or {}).get("expert_same_phones")
        if b and x:
            m["Buyer" + k] = f(b["share"], 2)
            m["Press" + k] = f(x["share"], 2)
    for src, key in [("Buyer", "buyer_same_phones"), ("Press", "expert_same_phones")]:
        sh = [v[key]["share"] for v in po.values() if v and v.get(key)]
        if sh:
            m[src + "ShareMin"], m[src + "ShareMax"] = f(min(sh), 2), f(max(sh), 2)
    ek =st.get("edge_kinds", {})
    m["NEdgesCatCat"] = str(ek.get("cat-cat", 0))
    m["NEdgesOld"] = str(ek.get("cat-ext", 0) + ek.get("ext-cat", 0))
    m["NEdgesBrand"] = str(sum(v for k, v in ek.items() if "group" in k))
    cr = camera_case_rows(k=1000)
    if cr:   # camera case study: largest move up and largest move down from sentiment ranking to EDR
        up = max(cr, key=lambda r: (r["r_sent"] - r["r_edr"], -r["r_edr"]))
        dn = max(cr, key=lambda r: (r["r_edr"] - r["r_sent"], -r["r_edr"]))
        for tag, r in [("Up", up), ("Down", dn)]:
            m[f"Case{tag}Name"] = r["name"]
            m[f"Case{tag}MP"] = f"{r['mp']:.0f}"
            m[f"Case{tag}Price"] = f"{r['price']:.1f}"
            m[f"Case{tag}Pos"], m[f"Case{tag}Neg"] = str(r["pos"]), str(r["neg"])
            m[f"Case{tag}From"], m[f"Case{tag}To"] = ordinal(r["r_sent"]), ordinal(r["r_edr"])
        m["CaseN"] = str(cr[0]["n"])
    m.update(data_counts())
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in m.items())



# ---- figures for the final report (complete tikzpictures, values read from results/) ---------------------------
FIG_RANKERS = [("price only", "Price only"), ("expert sentiment", "Press sentiment only"), ("sentiment", "Buyer sentiment"),
               ("pooled sentiment", "Pooled sentiment"), ("pRank", "pRank"), ("EDR, one γ", "EDR, one $\\gamma$"),
               ("EDR", "EDR"), ("EDR + graph", "EDR + graph"), ("EDR-MS, ungated", "EDR-MS, ungated"), ("EDR-MS", "EDR-MS (gated)")]
OURS = {"EDR", "EDR + graph", "EDR-MS", "EDR, one γ", "EDR-MS, ungated"}


def fig_real_mean():
    """Two panels: mean Spearman ρ over the four aspects, and the paired-bootstrap 95% CI of the gain over buyer sentiment."""
    ov = (load("real_eval.json") or {}).get("_overall") or {}
    rk = [(k, n) for k, n in FIG_RANKERS if k in ov]
    n = len(rk)
    yt = ",".join(str(i) for i in range(n))
    lab = ",".join("{" + nm + "}" for _, nm in rk)
    bars = []
    for i, (k, _) in enumerate(rk):
        sty = "oursbar" if k in OURS else "basebar"
        bars.append(f"\\addplot[{sty}] coordinates {{({ov[k]['mean_spearman']:.3f},{i})}};")
    pts = []
    for i, (k, _) in enumerate(rk):
        if k == "sentiment":
            continue
        x, (lo, hi) = ov[k]["diff_vs_sentiment"], ov[k]["ci95"]
        col = "oursc" if k in OURS else "basec"
        pts.append(f"\\addplot[{col}, only marks, mark=*, mark size=1.7pt, error bars/.cd, x dir=both, x explicit, "
                   f"error bar style={{line width=0.9pt, {col}}}] coordinates {{({x:.3f},{i}) -= ({x - lo:.3f},0) += ({hi - x:.3f},0)}};")
    common = (f"y dir=reverse, ytick={{{yt}}}, ymin=-0.6, ymax={n - 0.4}, scale only axis, height={0.42 * n:.2f}cm, "
              "tick label style={font=\\scriptsize}, axis x line*=bottom, axis y line*=left, xmajorgrids, grid style={gray!25}")
    return "\n".join([
        r"\begin{tikzpicture}",
        r"\begin{axis}[" + common + f", yticklabels={{{lab}}}, width=4.2cm, xmin=0, xmax=0.6, xbar, bar width=7pt, bar shift=0pt,"
        r" xlabel={\footnotesize mean Spearman $\rho$ over four aspects}, nodes near coords, nodes near coords style={font=\tiny},"
        r" every node near coord/.append style={/pgf/number format/.cd, fixed, fixed zerofill, precision=2}, point meta=x]",
        *bars,
        r"\end{axis}",
        r"\begin{axis}[" + common + r", xshift=6.9cm, yticklabels={}, width=3.9cm, xmin=-0.4, xmax=0.2, clip=false,"
        r" xlabel={\footnotesize gain over buyer sentiment, 95\% CI}, extra x ticks={0}, extra x tick style={grid=major, grid style={black!60, line width=0.6pt}}]",
        r"\addplot[draw=none] coordinates {(0,0)};",
        *pts,
        r"\end{axis}",
        r"\end{tikzpicture}"])


def fig_real_heat():
    """Per-aspect Spearman ρ as a table of shaded cells (blue: positive, orange: negative), numbers printed in each cell."""
    ev = load("real_eval.json") or {}
    aspects = [("BATTERY", "Battery"), ("CAMERA", "Camera"), ("PERFORMANCE", "Performance"), ("SCREEN", "Screen")]
    rk = [(k, nm) for k, nm in FIG_RANKERS if all(k in (((ev.get(a) or {}).get("proxy") or {})) for a, _ in aspects)]
    W, H = 1.45, 0.42
    out = [r"\begin{tikzpicture}[x=1cm, y=1cm, every node/.style={font=\scriptsize}]"]
    for j, (a, an) in enumerate(aspects):
        nprox = ev[a]["proxy"].get("n")
        out.append(f"\\node[anchor=south, align=center] at ({(j + 0.5) * W:.2f},0.05) {{{an}\\\\[-1pt]$n={nprox}$}};")
    for i, (k, nm) in enumerate(rk):
        y = -(i + 1) * H
        out.append(f"\\node[anchor=east] at (-0.08,{y + H / 2:.2f}) {{{nm}}};")
        for j, (a, _) in enumerate(aspects):
            v = ev[a]["proxy"][k]["spearman"]
            pct = int(round(min(abs(v), 0.9) / 0.9 * 70))
            fill = f"heatpos!{pct}!white" if v >= 0 else f"heatneg!{pct}!white"
            txt = "white" if pct > 50 else "black"
            out.append(f"\\fill[{fill}] ({j * W:.2f},{y:.2f}) rectangle ({(j + 1) * W:.2f},{y + H:.2f});"
                       f"\\node[text={txt}] at ({(j + 0.5) * W:.2f},{y + H / 2:.2f}) {{{f(v, 2)}}};")
    out.append(f"\\draw[white, line width=1pt] (0,0) grid[xstep={W}, ystep={H}] ({len(aspects) * W:.2f},{-len(rk) * H:.2f});")
    out.append(r"\end{tikzpicture}")
    return "\n".join(out)


def data_counts():
    """Counts for the dataset overview, from the text-free snapshot (aspect mentions on the four ranked aspects)."""
    g = json.loads((ROOT / "snapshot" / "real_graph.json").read_text())
    fit = {k for k, v in g["products"].items() if v["n_reviews"] >= 10 and v["proxies"].get("smartphone")}
    asp = lambda k: k.split("|")[1]
    ranked = sum(v["pos"] + v["neg"] for k, v in g["senti"].items() if asp(k) in ASPECTS)
    ranked_fit = sum(v["pos"] + v["neg"] for k, v in g["senti"].items() if asp(k) in ASPECTS and k.split("|")[0] in fit)
    allm = sum(v["pos"] + v["neg"] + v.get("neu", 0) for k, v in g["senti"].items())
    return {"NMentionsAll": f"{allm:,}".replace(",", "{,}"), "NMentionsRanked": f"{ranked:,}".replace(",", "{,}"),
            "NMentionsFitted": f"{ranked_fit:,}".replace(",", "{,}")}

def main():
    OUT.mkdir(exist_ok=True)
    for name, fn in [("absa", absa), ("absa_full", absa_full), ("synthetic", synthetic), ("multisource", multisource), ("multisource_inf", multisource_inf), ("real", real), ("real_main", lambda: real(keep=("price only", "sentiment", "pRank", "EDR", "EDR + graph"), ci_cols=("sentiment", "EDR"))), ("case_camera", case_camera), ("findings", findings), ("extraction", extraction), ("press_ablation", press_ablation), ("llm_pairwise", llm_pairwise), ("fig_real_mean", fig_real_mean), ("fig_real_heat", fig_real_heat), ("numbers", numbers)]:
        (OUT / f"{name}.tex").write_text(f"% generated by report/make_tables.py from results/ — do not edit\n{fn()}\n")
        print("wrote", OUT / f"{name}.tex")


if __name__ == "__main__":
    main()
