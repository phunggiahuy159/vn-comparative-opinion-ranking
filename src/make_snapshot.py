"""Text-free snapshot of the real-data inputs, so the ranking results can be reproduced without the private crawl.

Writes snapshot/real_graph.json and snapshot/real_graph_clean.json (spam-free run): per phone the name, brand, price,
review count and parsed spec proxies; aspect sentiment counts; linked comparisons with aspect, source, tie flag, ε and an
anonymised article id (no sentence text, no URL). Press sentiment counts are already tracked in data/expert_senti*.json.

Usage : .venv/bin/python src/make_snapshot.py
        .venv/bin/python src/real_rank.py --snapshot      # regenerates results/real_eval.json (Table 5) from the snapshot
"""
import hashlib
import json
from pathlib import Path

import spec_proxies as SP

ROOT = Path(__file__).resolve().parent.parent
KEEP = ("winner", "loser", "aspect", "conf", "eps", "source", "type")


def strip(g):
    px = SP.load(g["products"])
    prods = {k: {"name": v["name"], "brand": v["brand"], "price": v.get("price"), "n_reviews": v["n_reviews"],
                 "proxies": px.get(k)} for k, v in g["products"].items()}
    comps = [dict({k: c.get(k) for k in KEEP},
                  article=("a" + hashlib.sha1(c["url"].encode()).hexdigest()[:10]) if c.get("url") else None) for c in g["comps"]]
    return {"products": prods, "senti": g["senti"], "comps": comps}


def main():
    out = ROOT / "snapshot"
    out.mkdir(exist_ok=True)
    for tag in ("", "_clean"):
        src = ROOT / "data" / f"real_graph{tag}.json"
        if src.exists():
            (out / f"real_graph{tag}.json").write_text(json.dumps(strip(json.loads(src.read_text())), ensure_ascii=False, indent=0))
            print("wrote", out / f"real_graph{tag}.json")


if __name__ == "__main__":
    main()
