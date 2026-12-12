# One-command reproduction. CPU-only targets run locally; GPU training goes through Kaggle (see kaggle/push.sh).
PY := .venv/bin/python

.PHONY: all env absa-baseline synthetic findings data expert real demo report clean-figures

all: absa-baseline synthetic findings real demo report

env:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements.txt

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

expert:                   ## expert comparison candidates (VnExpress + GenK) and the silver sample; LLM extraction runs on Kaggle (see README)
	$(PY) src/expert_candidates.py
	$(PY) src/silver_sample.py --n_expert 64

real:                     ## real pipeline (needs data/ + PhoBERT checkpoint) → graph → expert sentiment → EDR rankings (+ ablations) → price-relativity test → opinion-spam robustness → graph-prior sparsity test → three-hop press labels
	$(PY) src/pipeline_real.py
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/expert_sentiment.py
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py --buyer_comps_only
	$(PY) src/price_relativity.py
	$(PY) src/opinion_spam.py
	$(PY) src/pipeline_real.py --exclude results/spam_flags.json --tag clean
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py --tag clean
	$(PY) experiments/graph_prior.py
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/expert_sentiment.py --extractor llm --labels results/llm_expert_aspects_thor.jsonl --tag thor
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PY) src/real_rank.py --press thor
	$(PY) src/press_label_eval.py score

demo:                     ## static demo page (aspect → ranked phones, rank intervals, evidence) → demo/index.html
	$(PY) src/make_demo.py

report:                   ## tables from results/ (report/make_tables.py), then both LaTeX reports (ICLR 2027 template, tectonic)
	$(PY) report/make_tables.py
	cd report && tectonic progress_report.tex && cp progress_report.pdf Group20_ProgressReport.pdf
	cd report && tectonic final_report.tex