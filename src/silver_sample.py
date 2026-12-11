"""Fixed sample of sentences for the silver-standard extractor comparison (src/extractor_agreement.py).

300 buyer comments with a comparative cue (UIT-ViSFD, data/comparative_candidates.jsonl, which carries the rule tuples) and
up to 200 expert-article sentences (data/expert_candidates.jsonl, VnExpress ids by default). Seeded, so every extractor sees the same sentences.
Output: data/silver_sample.jsonl   Usage: python src/silver_sample.py [--n_buyer 300 --n_expert 200 --seed 0]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from compare_rules import extract as rule_extract  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_buyer", type=int, default=300)
    ap.add_argument("--n_expert", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expert_prefix", default="vne-", help="expert pool = candidate ids with this prefix (VnExpress)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    buyer = [json.loads(l) for l in open(ROOT / "data" / "comparative_candidates.jsonl")]
    expert = [r for r in map(json.loads, open(ROOT / "data" / "expert_candidates.jsonl")) if r["id"].startswith(args.expert_prefix)]
    rows = []
    for r in rng.sample(buyer, min(args.n_buyer, len(buyer))):
        rows.append({"id": f"visfd-{r['id']}", "comment": r["comment"], "rule_tuples": r.get("rule_tuples", []), "source": "buyer"})
    for r in rng.sample(expert, min(args.n_expert, len(expert))):
        # rules on the sentence itself (without the "[Bài viết về: …]" context prefix)
        sent = r["comment"].split("] ", 1)[-1]
        rows.append({"id": r["id"], "comment": r["comment"], "rule_tuples": rule_extract(sent), "source": "expert",
                     "url": r.get("url"), "title_product": r.get("title_product")})
    with open(ROOT / "data" / "silver_sample.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} sentences -> data/silver_sample.jsonl")


if __name__ == "__main__":
    main()
