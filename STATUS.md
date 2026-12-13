# STATUS — read this first

Last updated: **13/12/2026 (UTC+7)**. The proposal is fixed. The instructor requires the proposal, progress report and final report to be consistent.
The progress report (`report/Group20_ProgressReport.pdf`) has been submitted and is frozen; its tables live in `report/tables/progress/`.

## 1. Summary
We mine Vietnamese phone reviews and tech-press articles for:
- aspect sentiment (PhoBERT),
- comparative quintuples (rules and Qwen LLMs),
- links from product mentions to catalogue phones.

We then rank phones per aspect. pRank (PageRank on the comparison graph, Zhang et al. 2010) is the main baseline.

Our method is **EDR (Expectation–Disconfirmation Ranking)**:
- latent quality explains both the comparisons (noisy Bradley–Terry) and the sentiment;
- sentiment is relative to an expectation set by price and brand, scaled by the price-relativity index γ.

Extensions:
- **EDR-MS**: press sentiment as a second reference point, model averaging over γ, and a press-relevance gate.
- **Dawid–Skene** estimation of extraction noise without gold labels.
- A **direct GLM test** of whether buyer sentiment is price-relative.
- A **product-line graph prior** (GMRF with the normalised Laplacian, λ averaged by evidence): phones of one line share their residual above the price expectation.
- **Three-hop chain-of-thought press labelling** (THOR-style: aspect → opinion or fact → polarity), compared with one-step few-shot and zero-shot prompts.

## 2. Headline results
| | Result | Where |
|---|---|---|
| ABSA, ViSFD test | XLM-R-large 0.822, PhoBERT-large 0.820, PhoBERT-base-v2 0.815 aspect#polarity F1; TF-IDF about 0.71 | `results/`, report Table 1 |
| Extraction (364 silver sentences, 14B reference) | 7B best: buyer pair F1 0.49, ε 0.11; press pair F1 0.59, ε 0.19. Rules find almost nothing in press text | `results/extractor_agreement.json`, `extractor_ds.json` |
| Simulation | EDR-MS keeps ρ 0.91–0.93 at every γ; pRank falls to 0.64; the gate protects against noisy press labels (cost ≤ 0.06) | `results/synthetic/` |
| **Real data** (21–35 phones per aspect, spec-sheet proxies) | mean ρ: **EDR 0.48**, EDR-MS 0.40, pRank 0.39, sentiment 0.38, price 0.27. EDR − sentiment = +0.11, CI [−0.02, 0.23]. Without the press comparisons EDR reaches 0.40, so the gain comes from them | `results/real_eval.json`, `real_eval_buyer_comps.json` |
| **Graph prior** (real data) | EDR + graph 0.51 vs EDR 0.48 (+0.03, CI [−0.01, 0.08]); spam-free data 0.56. With half the phones made sparse it beats EDR in 70–87% of 30 repetitions | `results/real_eval.json`, `graph_prior.json`, `figures/graph_prior.pdf` |
| NDCG@5 (real data) | Borda 0.80, EDR + graph 0.77, EDR 0.75, sentiment 0.70 | `results/real_eval.json` |
| **Press labels, 100-sentence stratified sample** (gold by Claude, to re-check) | F1: three-hop 0.47, zero-shot 0.45, few-shot 0.42 (three-hop − few-shot +0.06, CI [−0.08, 0.19]); precision 0.31 for all, recall 0.96 vs 0.66 | `results/press_label_eval.json`; sheet `data/press_eval_review.csv` (git-ignored) |
| Three-hop labels in the ranking | press-only ρ 0.26 → 0.32, ungated EDR-MS 0.31 → 0.39, gated EDR-MS 0.40 → 0.39 (no gain) | `results/real_eval_press_thor.json` |
| Press relevance gate (real data) | camera w = 0.63, battery 0.25, performance and screen 0 | `results/real_eval.json` |
| Price-relativity GLM | performance: price coefficient −1.00 (p = 0.016) at a fixed chip; other aspects n.s. | `results/price_relativity.json` |
| Press vs buyer positivity, same phones | press 0.81–0.93 vs buyers 0.49–0.67 | same |
| Opinion filtering | 96 of 1,894 reviews flagged as hype spam (24 identical 5-star reviews of one phone in 2.5 h). Unverified CellphoneS reviewers are more positive: 0.95 vs 0.69 (+0.26, CI 0.10–0.44). Removing the spam moves 30 of 43 phones in a star ranking but aspect rankings by ≤ 0.01 ρ | `results/opinion_spam.json`, `real_eval_clean.json` |
| Press-label spot-check (by Claude, to re-check) | 7B: 16 of 30 opinions correct, 10 of 10 "no opinion" correct; errors are mostly specs read as praise | `results/press_label_spotcheck.json`; review sheet `data/press_label_spotcheck_review.csv` (git-ignored) |

## 3. How to reproduce (CPU; GPU work runs on Kaggle via `kaggle/push.sh`)
```
.venv/bin/python src/pipeline_real.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/expert_sentiment.py --extractor llm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/real_rank.py      # add --buyer_comps_only for the ablation
.venv/bin/python src/price_relativity.py && .venv/bin/python src/make_demo.py
.venv/bin/python report/make_tables.py && (cd report && tectonic final_report.tex)
```
- The Kaggle LLM outputs (`results/llm_expert_aspects.jsonl`, `llm_expert_tuples_{3b,7b}.jsonl`) come from the kernel `phunggiahuy/vabsa-expert2`; the three-hop and zero-shot press labels (`llm_expert_aspects_thor.jsonl`, `_0shot.jsonl`) from `phunggiahuy/vabsa-thor`. `make real` runs the rest, including `experiments/graph_prior.py` and `src/press_label_eval.py score`.
- The tuple files quote article text, so they are git-ignored.
- Dawid–Skene is not identified on press candidates: the rules are silent there, which leaves two informative extractors (`results/extractor_ds_expert.json`).
  Press edges therefore use the 7B's press ε against the 14B (0.19).

## 4. Open items (team)
1. Request VCOM (VLSP 2023 ComOM) from VLSP. Do not use third-party re-uploads.
2. Hand-label the gold set: two annotators on the 364 silver sentences, following `docs/annotation_guidelines.md`. Run `src/gold_kit.py make`, then `load`, then score with `extractor_agreement.py --ref results/gold_comparisons.jsonl`.
3. Verify both press-label spot-checks; Claude did them, not a team member. The PhoBERT one found about 1/3 correct; the 7B one found 16/30 opinions correct (fill the `team_*` columns of `data/press_label_spotcheck_review.csv`). The report quotes both numbers.
   Also check the 100-sentence press-label sample: fill `team_gold` in `data/press_eval_review.csv` (format `CAMERA+;BATTERY-` or `none`; Claude's blind labels are in `claude_gold`), then run `src/press_label_eval.py score`, `report/make_tables.py` and recompile. Table 6 updates by itself.
4. Lab benchmarks (GSMArena battery hours, DXOMARK) for the phones covered, if available. Template: `data/benchmarks_template.csv`.
5. Slides: a 19-slide draft (with the graph-prior and three-hop slides) is in the owner's private Claude deck "Group 20 final presentation", with speaker notes; it exports to PowerPoint and PDF. Review it, add presenter names per section, and rehearse (about 15 minutes).

## 5. Conventions
- **No local GPU** (owner's request). Use Kaggle (account `phunggiahuy`) or CPU.
- **Crawling:** follow robots.txt, use 5 s delays and an honest user agent, store no reviewer names. Tinhte disallows our crawler, so it is not crawled.
- **Commits:** author `phunggiahuy159`, no co-author trailer. Never commit scraped data, checkpoints, slides or tokens.
- **Report style:** black-and-white layout with colour plots; decimals as 0.xx; no lecture codes in the text; student IDs under the names.
