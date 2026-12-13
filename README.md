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

**Results in one paragraph.** On 1,879 buyer reviews and 424 press articles, EDR ranks the 35 smartphones with at least ten
reviews closer to spec-sheet proxies than sentiment ranking and pRank: mean Spearman ρ = 0.45 over battery, camera, performance and
screen, against 0.38 and 0.39 (paired 95% CI of the gain over sentiment [−0.01, 0.13]; 21–35 phones per aspect). With press sentiment
through a relevance gate (EDR-MS) it reaches 0.46. Only 7 extracted press comparisons involve two ranked phones, too few to choose the
price-relativity γ on held-out data, so γ is averaged per aspect by its evidence; a controlled ablation shows the press comparisons then
change almost nothing. A product-line graph prior matches EDR on the full data and helps phones with few reviews only slightly (≤ 0.02 ρ). Three-hop
chain-of-thought labelling of press sentences raises recall (0.96 vs 0.66 on a stratified sample) but not the gated ranking. An LLM pairwise judge that builds 100 comparisons from separate press descriptions of two phones lowers EDR to 0.28 (pre-registered). In simulation,
multi-source EDR keeps ρ ≥ 0.91 at every level of price-relative sentiment, where pRank falls to 0.64.
`make snapshot` reproduces the real-data table from a text-free snapshot in `snapshot/`, without any crawled data.
- Reports (LaTeX, official ICLR 2027 template): [progress report](report/progress_report.tex) → `report/Group20_ProgressReport.pdf`; [final report](report/final_report.tex) → `report/Group20_Finalreport.pdf` (submission copy of `report/final_report.pdf`). Shared preamble `report/common.tex`, references `report/refs.bib`; every table and quoted number is generated from `results/` by `report/make_tables.py` (`make report`).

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
| `src/opinion_spam.py` | opinion filtering: near-repeated five-star reviews on burst days, verified vs. unverified reviewers; `pipeline_real.py --exclude results/spam_flags.json --tag clean` + `real_rank.py --tag clean` for the robustness run |
| `src/phone_graph.py`, `experiments/graph_prior.py` | product-line graph from names and prices (no specs); sparsity test: half the phones thinned to a share of their reviews → `results/graph_prior.json`, `figures/graph_prior.pdf` |
| `src/llm_aspect_thor.py`, `src/press_label_eval.py` | three-hop chain-of-thought press labels (target and aspect → opinion or fact → polarity; Kaggle) and their evaluation on a blind, stratified 100-sentence sample against one-step few-shot and zero-shot prompts |
| `src/llm_pairwise.py`, `src/modal_llm.py`, `experiments/llm_pairwise_ablation.py`, `experiments/llm_pairwise_sensitivity.py` | LLM pairwise judge: anonymised press evidence for two phones → which is better (zero-shot, few-shot, three-hop; both orders; Qwen2.5-14B via vLLM on Modal) → comparisons for EDR; pre-registered test in STATUS.md |
| `src/gold_kit.py`, `docs/annotation_guidelines.md` | human gold set for comparative extraction: annotation sheets, inter-annotator κ, conversion for `extractor_agreement.py --ref` |
| `src/entity_link.py` | product-mention linking (catalogue / brand group / external phone) |
| `src/crawl_tgdd.py`, `src/crawl_cellphones.py`, `src/crawl_prices.py`, `src/crawl_vnexpress.py`, `src/crawl_genk.py` | polite crawlers (robots.txt, 5 s delay, no reviewer names); prices + spec sheets |
| `src/pipeline_real.py`, `src/real_rank.py` | real data: reviews → ABSA + comparisons → graph → all rankers + EDR, benchmark evaluation |
| `src/spec_proxies.py`, `data/chip_perf_rank.csv` | spec-sheet ground truth (mAh, nits, MP) and chipset → Notebookcheck performance rank |
| `src/make_demo.py` | static demo page: aspect → phones ranked by EDR with rank intervals and the evidence behind each comparison (`make demo` → `demo/index.html`) |
| `src/aspect_importance.py` | real-data finding: star ratings vs aspect polarity (loss aversion) |
| `src/run_suite.py`, `configs/`, `kaggle/push.sh` | run GPU experiment suites on Kaggle via the CLI |
| `Makefile` | `make synthetic`, `make real`, `make press-labels`, `make snapshot`, `make demo`, `make test`, `make report`, `make all` |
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
