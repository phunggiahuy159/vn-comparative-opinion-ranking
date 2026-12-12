"""Expert aspect sentiment per phone, the second sentiment source of multi-source EDR (EDR-MS).

From 2025–2026 VnExpress and GenK articles, keep non-comparative sentences that are about exactly one catalogue phone:
the sentence names exactly one catalogue phone, or names none and the article's title names exactly one (implicit
subject). Comparative sentences are left to the comparison extractor, so no sentence is used twice. The PhoBERT ABSA model
(trained on buyer comments, run on CPU) labels aspect polarity; counts are aggregated per (phone, aspect).

The ABSA model transfers poorly to news prose, so the preferred labels come from an LLM (src/llm_aspect_sentiment.py, Kaggle):
  1. python src/expert_sentiment.py --dump        → data/expert_sentences.jsonl (sentences with an aspect keyword)
  2. src/llm_aspect_sentiment.py on Kaggle         → results/llm_expert_aspects.jsonl
  3. python src/expert_sentiment.py               → counts from the LLM labels (ABSA counts kept for comparison)
Output: data/expert_senti.json  {"<modelId>|<ASPECT>": {"pos", "neg", "neu"}}, data/expert_senti_absa.json,
        results/expert_senti_stats.json
Usage : HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python src/expert_sentiment.py [--dump] [--extractor auto|absa|llm]
"""
import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from compare_rules import MODEL  # noqa: E402
from entity_link import Catalogue  # noqa: E402
from pipeline_real import absa_counts, build_products, load_prices, load_reviews  # noqa: E402

CUE = re.compile(r"hơn|kém|không bằng|thua|ngang|tương đương|vượt|nhỉnh|so với", re.I)


def phones_in(text, cat, products, model_re):
    return {e for e in (cat.link(m.group(0)) for m in model_re.finditer(text)) if e in products}


def collect(years=("2025", "2026")):
    """Attributed expert sentences, with article counts (crawled, in the years, contributing)."""
    model_re = re.compile(MODEL, re.I)
    products = build_products(load_reviews(), load_prices())
    cat = Catalogue(products)
    sents, n_art, n_crawled, used = [], collections.Counter(), collections.Counter(), set()
    for src in ("vnexpress", "genk"):
        p = ROOT / "data" / f"{src}_articles.jsonl"
        if not p.exists():
            continue
        for line in open(p):
            a = json.loads(line)
            n_crawled[src] += 1
            if not a.get("text") or not any(re.search(rf"(/|^){y}\b", a.get("date", "")) for y in years):
                continue
            n_art[src] += 1
            title = phones_in(a.get("title", ""), cat, products, model_re)
            for s in re.split(r"(?<=[.!?])\s+|\n", a["text"]):
                s = s.strip()
                if len(s) < 25 or CUE.search(s):
                    continue
                ms = phones_in(s, cat, products, model_re)
                target = next(iter(ms)) if len(ms) == 1 else (next(iter(title)) if not ms and len(title) == 1 else None)
                if target:
                    cid = "exp-" + hashlib.md5((a["url"] + s).encode()).hexdigest()[:16]
                    sents.append({"commentId": cid, "content": s[:400], "modelId": target, "source": src,
                                  "phone": products[target]["name"]})
                    used.add((src, a["url"]))
    return list({s["commentId"]: s for s in sents}.values()), n_art, n_crawled, used


# sentences that can carry an opinion on a ranked aspect (keyword filter before the LLM, to save GPU time)
ASPECT_KW = re.compile(r"pin|sạc|mah|thời lượng|camera|ảnh|chụp|quay|zoom|ống kính|cảm biến|chip|hiệu năng|game|mượt|giật|lag|"
                       r"nóng|nhiệt|xử lý|snapdragon|dimensity|exynos|tensor|bionic|màn hình|hiển thị|độ sáng|nits|tần số quét|oled|amoled", re.I)


def counts_from_llm(sents, path):
    """{(phone, aspect): {pos, neg, neu}} from results/llm_expert_aspects.jsonl; sentences the LLM did not see count as none."""
    lab = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("parse_ok"):
            lab[r["id"]] = r["opinions"]
    out = collections.defaultdict(lambda: {"pos": 0, "neg": 0, "neu": 0})
    for s in sents:
        for o in lab.get(s["commentId"], []):
            out[(s["modelId"], o["aspect"])]["pos" if o["polarity"] == "positive" else "neg"] += 1
    return dict(out), len(lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", default=["2025", "2026"])
    ap.add_argument("--dump", action="store_true", help="write data/expert_sentences.jsonl (LLM input) and stop")
    ap.add_argument("--extractor", choices=["auto", "absa", "llm"], default="auto",
                    help="auto: LLM labels if results/llm_expert_aspects.jsonl exists, else the ABSA model")
    ap.add_argument("--labels", default="results/llm_expert_aspects.jsonl",
                    help="LLM label file (e.g. results/llm_expert_aspects_thor.jsonl for the three-hop prompt)")
    ap.add_argument("--tag", default="", help="write data/expert_senti_<tag>.json and results/expert_senti_stats_<tag>.json")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    sents, n_art, n_crawled, used = collect(args.years)
    print(f"{len(sents)} attributed expert sentences from {dict(n_art)} articles", flush=True)
    if args.dump:
        rows = [{"id": s["commentId"], "phone": s["phone"], "sentence": s["content"], "source": s["source"]}
                for s in sents if ASPECT_KW.search(s["content"])]
        with open(ROOT / "data" / "expert_sentences.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"wrote data/expert_sentences.jsonl: {len(rows)} sentences with an aspect keyword")
        return
    senti_absa, _ = absa_counts(sents, ROOT / "data" / "expert_absa_cache.jsonl")
    ranked = ("BATTERY", "CAMERA", "PERFORMANCE", "SCREEN")
    absa_out = {f"{p}|{a}": v for (p, a), v in senti_absa.items()}
    (ROOT / "data" / "expert_senti_absa.json").write_text(json.dumps(absa_out, ensure_ascii=False))
    llm_p = ROOT / args.labels
    extractor = "llm" if args.extractor == "llm" or (args.extractor == "auto" and llm_p.exists()) else "absa"
    n_llm = 0
    if extractor == "llm":
        senti, n_llm = counts_from_llm(sents, llm_p)
        out = {f"{p}|{a}": v for (p, a), v in senti.items()}
    else:
        out = absa_out
    (ROOT / "data" / f"expert_senti{sfx}.json").write_text(json.dumps(out, ensure_ascii=False))
    agg = lambda o, a: (sum(v["pos"] for k, v in o.items() if k.endswith("|" + a)), sum(v["neg"] for k, v in o.items() if k.endswith("|" + a)))
    stats = {"extractor": extractor, "llm_labelled_sentences": n_llm,
             "crawled_articles": dict(n_crawled), "articles_2025_26": dict(n_art),
             "articles": dict(collections.Counter(src for src, _ in used)), "attributed_sentences": len(sents),
             "sentences_by_source": dict(collections.Counter(s["source"] for s in sents)),
             "phones_with_expert_sentences": len({s["modelId"] for s in sents}),
             "mentions_by_aspect": {a: sum(agg(out, a)) for a in ranked},
             "phones_by_aspect": {a: sum(1 for k, v in out.items() if k.endswith("|" + a) and v["pos"] + v["neg"] > 0) for a in ranked},
             "pos_neg_by_aspect": {a: agg(out, a) for a in ranked},
             "absa_pos_neg_by_aspect": {a: agg(absa_out, a) for a in ranked}}
    (ROOT / "results" / f"expert_senti_stats{sfx}.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
