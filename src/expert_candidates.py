"""Candidate comparative sentences from recent expert articles (VnExpress, GenK), for LLM extraction (src/llm_extract.py).

Keeps sentences from articles in the catalogue's era (default: 2025–2026) that contain a comparative cue and mention
either two catalogue phones, or one catalogue phone other than the article's own (title) phone, or the title phone's
predecessor/rival. Each candidate carries the title phone, which plays the role of the implicit subject ("THIS").
Output: data/expert_candidates.jsonl   Usage: python src/expert_candidates.py [--years 2025 2026] [--sources vnexpress genk]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from compare_rules import MODEL  # noqa: E402
from entity_link import Catalogue  # noqa: E402
from pipeline_real import build_products, link_title, load_prices, load_reviews  # noqa: E402

CUE = re.compile(r"hơn|kém|không bằng|thua|ngang|tương đương|vượt|nhỉnh|so với|bằng", re.I)
RIVAL = re.compile(r"\b(đối thủ|thế hệ trước|người tiền nhiệm)\b", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", default=["2025", "2026"])
    ap.add_argument("--sources", nargs="+", default=["vnexpress", "genk"])
    ap.add_argument("--out", default="data/expert_candidates.jsonl")
    args = ap.parse_args()
    model_re = re.compile(MODEL, re.I)
    products = build_products(load_reviews(), load_prices())
    cat = Catalogue(products)
    out, seen = [], set()
    prefix = {"vnexpress": "vne", "genk": "genk"}
    arts = [(src, json.loads(l)) for src in args.sources if (ROOT / "data" / f"{src}_articles.jsonl").exists()
            for l in open(ROOT / "data" / f"{src}_articles.jsonl")]
    n_src = {}
    for src, a in arts:
        # VnExpress dates look like "Thứ năm, 12/3/2026, 10:00 (GMT+7)", GenK dates are ISO "2026-03-12T10:00:00+07:00"
        if not a.get("text") or not any(re.search(rf"(/|^){y}\b", a.get("date", "")) for y in args.years):
            continue
        this = link_title(cat, a["title"])
        this = this if this in products else None
        for sent in re.split(r"(?<=[.!?])\s+", a["text"]):
            sent = sent.strip()
            if not CUE.search(sent) or sent in seen:
                continue
            ms = {cat.link(m.group(0)) for m in model_re.finditer(sent)} & set(products)
            if len(ms) >= 2 or (this and ms - {this}) or (this and RIVAL.search(sent)):
                seen.add(sent)
                ctx = f"[Bài viết về: {products[this]['name']}] " if this else ""
                n_src[src] = n_src.get(src, 0) + 1
                out.append({"id": f"{prefix[src]}-{n_src[src] - 1}", "comment": ctx + sent[:600], "url": a["url"],
                            "title_product": this, "rule_tuples": []})
    with open(ROOT / args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} candidate sentences {n_src} -> {args.out}")


if __name__ == "__main__":
    main()
