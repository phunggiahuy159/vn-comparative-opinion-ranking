# Vietnamese Aspect-Based Opinion Mining and Comparative Product Ranking

IT4868E Web Mining (HUST), capstone project, Group 20:
Phùng Gia Huy (20235506), Vũ Hải An (20235468), Chu Xuân Minh (20235527), Nguyễn Bình Anh (20235470).

We mine Vietnamese smartphone reviews for aspect sentiment and comparative opinions, rank phones per aspect
(battery, camera, performance, screen) and validate the rankings against objective benchmarks. Our model **EDR
(Expectation–Disconfirmation Ranking)** jointly explains comparisons (Bradley–Terry) and expectation-adjusted
sentiment. It corrects the popularity and price-relative-sentiment biases of PageRank-style rankers such as pRank
(Zhang et al., 2010).

- **Current status, open items and next steps: [STATUS.md](STATUS.md)** ← start here
- Full plan, design decisions, related work: [PLAN.md](PLAN.md)

**Results in one paragraph.** On 1,894 buyer reviews and 554 press articles, EDR ranks phones closest to spec-sheet proxies:
mean Spearman ρ = 0.48 over battery, camera, performance and screen. That compares with 0.38 for sentiment ranking, 0.39 for pRank and
0.27 for price. The paired 95% CI of the gain over sentiment is [−0.02, 0.23], with 21–35 phones per aspect. The gain comes from
head-to-head comparisons extracted from press articles by Qwen2.5-7B: without them EDR reaches 0.40. A product-line graph prior (phones of one line share how far they sit above their price expectation) raises EDR to 0.51 and ranks phones with few or no reviews better in 70–87% of resampled sparse settings. Three-hop chain-of-thought labelling of press sentences raises recall (0.96 vs 0.66 on a stratified sample) but not the gated ranking. In simulation, multi-source EDR
keeps ρ ≥ 0.91 at every level of price-relative sentiment, where pRank falls to 0.64.
- Reports (LaTeX, official ICLR 2027 template): [progress report](report/progress_report.tex) → `report/Group20_ProgressReport.pdf`; [final report](report/final_report.tex) → `report/final_report.pdf`. Shared preamble `report/common.tex`, references `report/refs.bib`; every table and quoted number is generated from `results/` by `report/make_tables.py` (`make report`).

## Layout
| Path | What |
|---|---|
| `src/edr.py` | **EDR, our model**: hedonic expectation + disconfirmation + noisy Bradley–Terry, Laplace posterior and evidence; multi-source EDR-MS (press as a second reference point, γ anchored at 0); γ by held-out comparisons or Bayesian model averaging per aspect; optional product-line graph prior (GMRF, normalised Laplacian, λ averaged by evidence) |
| `src/baselines.py` | baseline rankers: win-rate, Bradley–Terry, PageRank (+variants), PPR, random walker, pRank (Zhang 2010), fusion; metrics |
| `experiments/synthetic.py` | synthetic experiments: E1 main table, E2 break-even, E3 sparsity, calibration → `results/synthetic/`, `figures/` |
| `experiments/multisource.py` | E4: multi-source simulation (buyer + expert sources, wrong-anchor condition, expert coverage) and γ recovery → `results/synthetic/e4_multisource.json`, `figures/multisource.pdf` |
| `src/absa_baseline.py`, `src/absa_transformer.py`, `src/absa_infer.py` | ABSA: TF-IDF baseline, PhoBERT multi-task training, CPU inference |
| `src/compare_rules.py`, `src/llm_extract.py` | comparative quintuple extraction: rules and Qwen2.5 few-shot (3B/7B/14B, Kaggle) |
| `src/expert_candidates.py`, `src/silver_sample.py`, `src/extractor_agreement.py` | expert-article comparison candidates; extractor agreement with a 14B reference annotator and direction-error rate ε |
| `src/extractor_ds.py` | Dawid–Skene latent-class EM over extractors (rules, Qwen2.5-3B/7B/14B): per-extractor confusion matrices, direction-error ε and per-edge flip probability without gold labels |
| `src/expert_sentiment.py`, `src/llm_aspect_sentiment.py` | press aspect sentiment per phone (second source of EDR-MS): sentences about one phone from VnExpress/GenK, labelled by Qwen2.5-7B on Kaggle (ABSA labels kept for comparison) |
| `src/price_relativity.py` | direct test of price-relative buyer sentiment (binomial GLM, quasi-binomial SEs) and buyer vs. press positivity |
| `src/opinion_spam.py` | opinion filtering: duplicate and same-day burst hype spam, verified vs. unverified reviewers; `pipeline_real.py --exclude results/spam_flags.json --tag clean` + `real_rank.py --tag clean` for the robustness run |
| `src/phone_graph.py`, `experiments/graph_prior.py` | product-line graph from names and prices (no specs); sparsity test: half the phones thinned to a share of their reviews → `results/graph_prior.json`, `figures/graph_prior.pdf` |
| `src/llm_aspect_thor.py`, `src/press_label_eval.py` | three-hop chain-of-thought press labels (target and aspect → opinion or fact → polarity; Kaggle) and their evaluation on a blind, stratified 100-sentence sample against one-step few-shot and zero-shot prompts |
| `src/gold_kit.py`, `docs/annotation_guidelines.md` | human gold set for comparative extraction: annotation sheets, inter-annotator κ, conversion for `extractor_agreement.py --ref` |
| `src/entity_link.py` | product-mention linking (catalogue / brand group / external phone) |
| `src/crawl_tgdd.py`, `src/crawl_cellphones.py`, `src/crawl_prices.py`, `src/crawl_vnexpress.py`, `src/crawl_genk.py` | polite crawlers (robots.txt, 5 s delay, no reviewer names); prices + spec sheets |
| `src/pipeline_real.py`, `src/real_rank.py` | real data: reviews → ABSA + comparisons → graph → all rankers + EDR, benchmark evaluation |
| `src/spec_proxies.py`, `data/chip_perf_rank.csv` | spec-sheet ground truth (mAh, nits, MP) and chipset → Notebookcheck performance rank |
| `src/make_demo.py` | static demo page: aspect → phones ranked by EDR with rank intervals and the evidence behind each comparison (`make demo` → `demo/index.html`) |
| `src/aspect_importance.py` | real-data finding: star ratings vs aspect polarity (loss aversion) |
| `src/run_suite.py`, `configs/`, `kaggle/push.sh` | run GPU experiment suites on Kaggle via the CLI |
| `Makefile` | `make synthetic`, `make real`, `make demo`, `make report`, `make all` |
| `results/`, `figures/` | metrics, study outputs, figures (checkpoints and crawled text are git-ignored) |

## Setup
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt && .venv/bin/python -m playwright install chromium
.venv/bin/python src/absa_baseline.py            # ~1 min, CPU
make synthetic                                   # all synthetic experiments + figures (~12 min CPU)
make real demo                                   # real-data rankings, then open demo/index.html (needs crawled data)
make report                                      # build both LaTeX reports (XeLaTeX via tectonic)
```
Crawled data and model checkpoints are not in git. Re-create them with the crawlers and `src/absa_transformer.py`.
