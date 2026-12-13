# One-command reproduction. CPU-only targets run locally; GPU training goes through Kaggle (see kaggle/push.sh).
PY := .venv/bin/python

.PHONY: all env absa-baseline synthetic findings data expert extraction real press-labels llm-judge snapshot demo test report slides

all: absa-baseline synthetic findings real demo report

env:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements-lock.txt   # pinned versions; requirements.txt lists the direct dependencies

absa-baseline:            ## TF-IDF + LR on UIT-ViSFD (~1 min)
	$(PY) src/absa_baseline.py

synthetic:                ## E1 main table, E2 break-even, E3 sparsity, E4 multi-source → results/synthetic, figures/ (~40 min CPU)
	$(PY) experiments/synthetic.py
	$(PY) experiments/multisource.py

findings:                 ## real-data finding: aspect importance / loss aversion on ViSFD
	$(PY) src/aspect_importance.py

data:                     ## polite crawls (robots.txt, 5 s delay) — slow; resumable
	$(PY) -u src/crawl_tgdd.py
	$(PY) -u src/crawl_prices.py data/tgdd_phone_urls.txt
	$(PY) -u src/crawl_vnexpress.py
	$(PY) -u src/crawl_genk.py
	$(PY) src/crawl_cellphones.py --targets && $(PY) -u src/crawl_cellphones.py

expert:                   ## expert comparison candidates (VnExpress + GenK) and the silver sample (buyer candidates from the rules first); LLM extraction runs on Kaggle (see README)
	$(PY) src/compare_rules.py
	$(PY) src/expert_candidates.py
	$(PY) src/silver_sample.py --n_expert 64

extraction:               ## extractor agreement with the 14B silver reference (pair and strict F1, ε) and Dawid–Skene ε (needs the Kaggle silver_*.jsonl)
	$(PY) src/extractor_agreement.py --ref results/silver_14b.jsonl --sys rules=data/silver_sample.jsonl:rule_tuples 3B=results/silver_3b.jsonl 7B=results/silver_7b.jsonl
	$(PY) src/extractor_ds.py --sys rules=data/silver_sample.jsonl:rule_tuples 3B=results/silver_3b.jsonl 7B=results/silver_7b.jsonl 14B=results/silver_14b.jsonl --out results/extractor_ds.json

real:                     ## core real-data run (needs data/ and the cached PhoBERT predictions): graph → press sentiment → rankings and ablations → price-relativity test → opinion-spam robustness → graph-prior sparsity test
	$(PY) src/pipeline_real.py
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/expert_sentiment.py --extractor llm
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py --buyer_comps_only
	$(PY) experiments/press_ablation.py
	$(PY) src/price_relativity.py
	$(PY) src/opinion_spam.py
	$(PY) src/pipeline_real.py --exclude results/spam_flags.json --tag clean
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py --tag clean
	$(PY) experiments/graph_prior.py

press-labels:             ## optional: three-hop press labels (Kaggle outputs) in the ranking, and their evaluation on the hand-labelled sample (data/press_eval_review.csv)
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/expert_sentiment.py --extractor llm --labels results/llm_expert_aspects_thor.jsonl --tag thor
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py --press thor
	$(PY) src/press_label_eval.py score

demo:                     ## static demo page (aspect → ranked phones, rank intervals, evidence) → demo/index.html
	$(PY) src/make_demo.py

llm-judge:                ## LLM pairwise judge: prompts → Modal (vLLM, Qwen2.5-14B; MODAL_PROFILE must be set) → comparisons → pre-registered analysis
	$(PY) src/llm_pairwise.py build
	.venv/bin/modal run src/modal_llm.py
	$(PY) src/llm_pairwise.py score
	$(PY) experiments/llm_pairwise_ablation.py
	$(PY) experiments/llm_pairwise_sensitivity.py

snapshot:                 ## write the text-free snapshot (snapshot/real_graph*.json) and check that it reproduces results/real_eval.json
	$(PY) src/make_snapshot.py
	$(PY) src/real_rank.py --snapshot

test:                     ## regression tests for metrics, linking, extraction scoring and the rule extractor
	$(PY) -m pytest -q tests

report:                   ## tables from results/ (report/make_tables.py) and the final report; the submitted progress report is frozen and never rebuilt
	$(PY) report/make_tables.py
	cd report && tectonic final_report.tex && cp final_report.pdf Group20_Finalreport.pdf

slides:                   ## Beamer deck slide/Group20_Slide.pdf (numbers from report/tables/numbers.tex)
	$(PY) report/make_tables.py
	cd slide && tectonic Group20_Slide.tex
