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
| ABSA, ViSFD test | XLM-R-large 0.822, PhoBERT-large 0.820, PhoBERT-base-v2 0.814 ± 0.001 (3 seeds) aspect#polarity F1; TF-IDF about 0.71 | `results/`, report Table 1 |
| Extraction (364 silver sentences, 14B reference) | 7B best: buyer pair F1 0.49, strict F1 (same phones, aspect, winner) 0.31, ε 0.08; press pair F1 0.59, strict 0.31, ε 0.19 (VnExpress only). Rules: pair precision 0.79, recall 0.14 | `results/extractor_agreement.json`, `extractor_ds.json` |
| Simulation | EDR-MS keeps ρ 0.91–0.93 at every γ; pRank falls to 0.64; the gate protects against noisy press labels (cost ≤ 0.06) | `results/synthetic/` |
| **Real data** (35 smartphones, 21–35 per aspect, spec-sheet proxies) | mean ρ: **EDR-MS 0.46**, **EDR 0.45**, EDR + graph 0.45, pRank 0.39, sentiment 0.38, EDR with one γ for all aspects 0.34, price 0.27. EDR − sentiment +0.06 [−0.01, 0.13]; EDR-MS − sentiment +0.08 [0.00, 0.14]. γ averaged per aspect by evidence (posterior means 0.12–0.24) | `results/real_eval.json` |
| **γ and press comparisons** | Only 7 of the 19 entity comparisons can referee γ (4 screen, 2 camera, 1 performance, 0 battery; 3 articles), below the 15 needed, so γ is averaged per aspect. Controlled ablation: with γ averaged the press comparisons change nothing (0.45 → 0.45); at fixed γ = 0.75 they help (0.49 → 0.52) but nothing chooses that γ. EDR-MS without press comparisons: 0.47 | `results/press_ablation.json`, `real_eval_buyer_comps.json` |
| **Graph prior** (real data) | full data: EDR + graph 0.45 vs EDR 0.45 (+0.00 [−0.01, 0.02]). Sparsity test (half the phones thinned, 30 repetitions): +0.01 to +0.02 when 10–50% of reviews are kept (better in 73–87% of runs); no gain with none (0.39 vs 0.38) or all kept | `results/real_eval.json`, `graph_prior.json`, `figures/graph_prior.pdf` |
| NDCG@5 (real data, tie-aware) | EDR + graph 0.76, Borda 0.76, EDR 0.75, EDR-MS 0.74, pRank 0.73, sentiment 0.72, price 0.65 | `results/real_eval.json` |
| **Press labels, 100-sentence stratified sample** (gold by Claude, to re-check) | F1: three-hop 0.47, zero-shot 0.45, few-shot 0.42 (three-hop − few-shot +0.06, CI [−0.08, 0.19]); precision 0.31 for all, recall 0.96 vs 0.66 | `results/press_label_eval.json`; sheet `data/press_eval_review.csv` (git-ignored) |
| Three-hop labels in the ranking | press-only ρ 0.25 → 0.29 (three aspects; screen undefined), ungated EDR-MS 0.37 → 0.39, gated EDR-MS 0.46 → 0.44 (no gain) | `results/real_eval_press_thor.json` |
| Press relevance gate (real data) | camera w = 0.59, battery 0.25, performance and screen 0 | `results/real_eval.json` |
| Price-relativity GLM | performance: price coefficient −0.98 (27 phones, p = 0.017; ≈0.07 after Bonferroni for 4 aspects, so suggestive) at a fixed chip; other aspects n.s.; screen has only 7 phones | `results/price_relativity.json` |
| Press vs buyer positivity, same phones | press 0.81–0.93 vs buyers 0.49–0.67 | same |
| Opinion filtering | 96 reviews flagged (near-repeated five-star reviews of one phone on a day with ≥ 3 of them; 24 identical in 2.5 h); not verified as manipulation. Unverified CellphoneS reviewers are more positive: 0.95 vs 0.67 (+0.28, CI 0.10–0.48). Removing them moves 29 of 43 phones in a star ranking but aspect rankings by ≤ 0.02 ρ | `results/opinion_spam.json`, `real_eval_clean.json` |
| Press-label spot-check (by Claude, to re-check) | 7B: 16 of 30 opinions with the right aspect and polarity (12 also the right phone), 10 of 10 "no opinion" correct; errors are mostly specs read as praise | `results/press_label_spotcheck.json`; review sheet `data/press_label_spotcheck_review.csv` (git-ignored) |

## 2b. Pre-registered: LLM pairwise judge (written 13/12/2026 before the run)
- **Method:** Qwen2.5-14B-Instruct (Modal, greedy) reads the press sentences about phone A and about phone B (anonymised: names, brands, chips, brand features and all numbers masked; at most 8 per phone and aspect) and answers which is better on the aspect. Both orders are asked; only verdicts consistent across orders become comparisons, with ε from Dawid–Skene over the 3 anonymised prompts × 2 orders. They enter EDR's Bradley–Terry term as source `llm_pairwise`.
- **Primary outcome:** mean Spearman ρ over the four aspects of EDR (buyer sentiment + buyer and press comparisons + LLM comparisons from the three-hop prompt) against the same EDR without the LLM comparisons, γ averaged per aspect in both (procedure held fixed), paired bootstrap 95% CI. Reported whatever the sign.
- **Secondary:** (i) the main rule (γ chosen on held-out comparisons when ≥ 15 are usable, folds by phone pair) applied with the LLM comparisons; (ii) zero-shot vs few-shot vs three-hop; (iii) anonymised vs named (leakage); (iv) pairwise vs pointwise (1–5 score per phone); (v) position inconsistency.

**Result (13/12/2026, Modal H100):** 352 pairs → 100 three-hop comparisons (consistent across orders; position flips ≤ 4%). Primary: EDR 0.45 → **0.28** (−0.17 [−0.28, −0.07]); every prompt hurts (zero-shot 0.30, few-shot 0.33, names kept 0.37). The held-out γ rule (107 usable) picks γ = 1 → 0.30. Verdicts agree with the spec order in 64–69% of pairs (78% with names). Added after the run: Dawid–Skene ε ≈ 0 is too optimistic (one model, correlated errors), but even at ε = 0.4 the change is −0.09 [−0.16, −0.02]. Files: `results/llm_pairwise_{stats,ablation,sensitivity}.json`, `llm_pairwise_comps_*.jsonl` (no text); report Table 8; slide "llmjudge".

## 3. How to reproduce (CPU; GPU work runs on Kaggle via `kaggle/push.sh`)
Without any crawled data: `.venv/bin/python src/real_rank.py --snapshot` re-runs every ranker on `snapshot/real_graph.json`
(catalogue, spec proxies, aspect counts, comparisons without text, article ids hashed) and reproduces `results/real_eval.json` exactly.
`make test` runs the unit tests (ranking metrics, entity linking, extraction scoring, comparison rules).

With the crawled data (`make real` runs all of this, pinned versions in `requirements-lock.txt`):
```
.venv/bin/python src/pipeline_real.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/expert_sentiment.py --extractor llm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/real_rank.py      # add --buyer_comps_only for the ablation
.venv/bin/python src/price_relativity.py && .venv/bin/python src/make_demo.py
.venv/bin/python report/make_tables.py && (cd report && tectonic final_report.tex)
```
- The Kaggle LLM outputs (`results/llm_expert_aspects.jsonl`, `llm_expert_tuples_{3b,7b}.jsonl`) come from the kernel `phunggiahuy/vabsa-expert2`; the three-hop and zero-shot press labels (`llm_expert_aspects_thor.jsonl`, `_0shot.jsonl`) from `phunggiahuy/vabsa-thor`. `make real` runs the rest, including the press ablation and `experiments/graph_prior.py`; `make press-labels` runs the three-hop ranking and `src/press_label_eval.py score`.
- The tuple files quote article text, so they are git-ignored.
- Dawid–Skene is not identified on press candidates: the rules are silent there, which leaves two informative extractors (`results/extractor_ds_expert.json`).
  Press edges therefore use the 7B's press ε against the 14B (0.19).

## 4. Open items (team)
0. **Method change, 13/12** (after an external review): γ is now chosen on held-out comparisons only with ≥ 15 usable ones; otherwise averaged per aspect by evidence. Our earlier 0.48 came from γ = 0.75 picked on mostly empty folds; that number is retired. The joint one-γ model is shown alongside (0.34). Entity linking keeps 4G/5G variants apart; ambiguous CellphoneS variant pages are dropped; feature phones are out of the ranked cohort.
   Please audit the 19 → 7 usable comparisons (`results/real_eval.json`, `gamma_selection`).
1. VCOM (VLSP 2023 ComOM) is skipped (team decision, 13/12/2026): comparative extraction is evaluated on the 364-sentence silver set and, once labelled, the team's gold set. Do not use third-party re-uploads of VCOM.
2. Hand-label the gold set: two annotators on the 364 silver sentences, following `docs/annotation_guidelines.md`. The sheets `data/gold_sheet_{A,B}.csv` were regenerated with 5 slots per sentence. Run `src/gold_kit.py make`, then `load` (it writes a draft until disagreements are adjudicated), then score with `extractor_agreement.py --ref results/gold_comparisons.jsonl`.
3. Verify both press-label spot-checks; Claude did them, not a team member. The PhoBERT one found about 1/3 correct; the 7B one found 16/30 opinions correct (fill the `team_*` columns of `data/press_label_spotcheck_review.csv`). The report quotes both numbers.
   Also check the 100-sentence press-label sample: fill `team_gold` in `data/press_eval_review.csv` (format `CAMERA+;BATTERY-` or `none`; Claude's blind labels are in `claude_gold`), then run `src/press_label_eval.py score`, `report/make_tables.py` and recompile. The press-label table updates by itself (the scorer uses team labels only once all 100 are filled, and never mixes them with Claude's).
4. Lab benchmarks (GSMArena battery hours, DXOMARK) for the phones covered, if available. Template: `data/benchmarks_template.csv`.
5. Slides: 15 slides for a 10-minute talk (course limit: 15 pages, submitted as `Group20_Slide.pdf`), in the owner's Claude deck "Group 20 final presentation", with the explanations in the speaker notes. Export it as PDF from the deck page, name it `Group20_Slide.pdf`, add presenter names per section and rehearse.

## 5. Conventions
- **No local GPU** (owner's request). Use Kaggle (account `phunggiahuy`) or CPU.
- **Crawling:** follow robots.txt, use 5 s delays and an honest user agent, store no reviewer names. Tinhte disallows our crawler, so it is not crawled.
- **Commits:** author `phunggiahuy159`, no co-author trailer. Never commit scraped data, checkpoints, slides or tokens.
- **Report style:** black-and-white layout with colour plots; decimals as 0.xx; no lecture codes in the text; student IDs under the names.
