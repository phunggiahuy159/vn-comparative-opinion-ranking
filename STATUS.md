# STATUS — read this first

Last updated: **12/12/2026 (UTC+7)**. The proposal is fixed. The instructor requires the proposal, progress report and final report to be consistent.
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

## 2. Headline results
| | Result | Where |
|---|---|---|
| ABSA, ViSFD test | XLM-R-large 0.822, PhoBERT-large 0.820, PhoBERT-base-v2 0.815 aspect#polarity F1; TF-IDF about 0.71 | `results/`, report Table 1 |
| Extraction (364 silver sentences, 14B reference) | 7B best: buyer pair F1 0.49, ε 0.11; press pair F1 0.59, ε 0.19. Rules find almost nothing in press text | `results/extractor_agreement.json`, `extractor_ds.json` |
| Simulation | EDR-MS keeps ρ 0.91–0.93 at every γ; pRank falls to 0.64; the gate protects against noisy press labels (cost ≤ 0.06) | `results/synthetic/` |
| **Real data** (21–35 phones per aspect, spec-sheet proxies) | mean ρ: **EDR 0.48**, EDR-MS 0.40, pRank 0.39, sentiment 0.38, price 0.27. EDR − sentiment = +0.11, CI [−0.02, 0.23]. Without the press comparisons EDR reaches 0.40, so the gain comes from them | `results/real_eval.json`, `real_eval_buyer_comps.json` |
| Press relevance gate (real data) | camera w = 0.63, battery 0.25, performance and screen 0 | `results/real_eval.json` |
| Price-relativity GLM | performance: price coefficient −1.00 (p = 0.016) at a fixed chip; other aspects n.s. | `results/price_relativity.json` |
| Press vs buyer positivity, same phones | press 0.81–0.93 vs buyers 0.49–0.67 | same |

## 3. How to reproduce (CPU; GPU work runs on Kaggle via `kaggle/push.sh`)
```
.venv/bin/python src/pipeline_real.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/expert_sentiment.py --extractor llm
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/real_rank.py      # add --buyer_comps_only for the ablation
.venv/bin/python src/price_relativity.py && .venv/bin/python src/make_demo.py
.venv/bin/python report/make_tables.py && (cd report && tectonic final_report.tex)
```
- The Kaggle LLM outputs (`results/llm_expert_aspects.jsonl`, `llm_expert_tuples_{3b,7b}.jsonl`) come from the kernel `phunggiahuy/vabsa-expert2`.
- The tuple files quote article text, so they are git-ignored.
- Dawid–Skene is not identified on press candidates: the rules are silent there, which leaves two informative extractors (`results/extractor_ds_expert.json`).
  Press edges therefore use the 7B's press ε against the 14B (0.19).

## 4. Open items (team)
1. Push the local commits (`git push`); the remote has 4eb63d6.
2. Request VCOM (VLSP 2023 ComOM) from VLSP. Do not use third-party re-uploads.
3. Hand-label a gold set of about 200–300 comparison sentences, then re-measure ε (it replaces the silver reference).
4. Verify the press labels: the PhoBERT spot-check (about 1/3 correct on 40 sentences) was done by Claude, not by a team member. Also spot-check the 7B press labels.
5. Lab benchmarks (GSMArena battery hours, DXOMARK) for the phones covered, if available. Template: `data/benchmarks_template.csv`.
6. Slides for the final presentation. Lead with the web-mining pipeline and findings; keep the Bayesian model to one or two slides.
7. Optional, to cover L06-03: opinion-spam / near-duplicate review detection.

## 5. Conventions
- **No local GPU** (owner's request). Use Kaggle (account `phunggiahuy`) or CPU.
- **Crawling:** follow robots.txt, use 5 s delays and an honest user agent, store no reviewer names. Tinhte disallows our crawler, so it is not crawled.
- **Commits:** author `phunggiahuy159`, no co-author trailer. Never commit scraped data, checkpoints, slides or tokens.
- **Report style:** black-and-white layout with colour plots; decimals as 0.xx; no lecture codes in the text; student IDs under the names.
