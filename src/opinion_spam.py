"""Opinion filtering: flag likely spam among the buyer reviews (hype spam in the sense of the opinion-filtering task).

Signals (each review can carry several):
  duplicate  the same normalised text (digits and punctuation removed, >= 5 words) appears >= 2 times in the corpus
             (re-posts in the same minute, copy-paste or templated reviews); the earliest copy is kept, the others are
             flagged. Short generic texts ("tốt", "ok") are not counted
  burst      >= 3 five-star reviews of one product on the same calendar day *and* near-identical text among them
             (character 4-gram Jaccard >= 0.8 with another review of that burst)
  unverified CellphoneS marks the reviewer as not having bought the phone (thegioididong reviews all carry a purchase date)

Flagged for removal = duplicate or burst. Unverified reviews are only compared, not removed, because 78% of CellphoneS
reviews are unverified. CellphoneS reviews in our crawl all carry 4 or 5 stars, so the comparison uses the share of positive
aspect opinions (PhoBERT ABSA, data/real_absa_cache.jsonl) on the four ranked aspects.

Output: results/opinion_spam.json (statistics), results/spam_flags.json (review ids to exclude; no review text)
Usage : .venv/bin/python src/opinion_spam.py
"""
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline_real import load_reviews  # noqa: E402


def norm(s):
    s = unicodedata.normalize("NFC", s.lower())
    return re.sub(r"[\W\d_]+", " ", s).strip()


def shingles(s, k=4):
    s = norm(s)
    return {s[i:i + k] for i in range(max(len(s) - k + 1, 1))}


def jaccard(a, b):
    return len(a & b) / max(len(a | b), 1)


def boot_diff(x, y, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(B)]
    return round(float(x.mean() - y.mean()), 3), [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]


def main():
    rs = load_reviews()
    cps_raw = {}
    p = ROOT / "data" / "cps_reviews.jsonl"
    if p.exists():
        for line in open(p):
            c = json.loads(line)
            cps_raw[f"cps-{c['id']}"] = c
    flags = collections.defaultdict(set)

    # duplicate content
    texts = collections.defaultdict(list)
    for r in rs:
        t = norm(r["content"])
        if len(t.split()) >= 5:
            texts[t].append(r)
    dup_kind = collections.Counter()
    for t, group in texts.items():
        if len(group) >= 2:
            group = sorted(group, key=lambda r: str(r.get("createdDate")))
            same_minute = len({str(r.get("createdDate"))[:16] for r in group}) == 1
            dup_kind["repost_same_minute" if same_minute else "copy_other_time"] += len(group) - 1
            for r in group[1:]:
                flags[r["commentId"]].add("duplicate")

    # bursts of near-identical five-star reviews
    day = collections.defaultdict(list)
    for r in rs:
        if str(r.get("score")) == "5" and r.get("createdDate"):
            day[(str(r["modelId"]), str(r["createdDate"])[:10])].append(r)
    n_burst_days = 0
    for (_, _), group in day.items():
        if len(group) < 3:
            continue
        sh = [shingles(r["content"]) for r in group]
        hit = False
        for i, r in enumerate(group):
            if any(jaccard(sh[i], sh[j]) >= 0.8 for j in range(len(group)) if j != i):
                flags[r["commentId"]].add("burst")
                hit = True
        n_burst_days += hit

    unverified = {cid for cid, c in cps_raw.items() if str(c.get("is_purchased")) == "False"}
    flagged = {cid for cid, f in flags.items() if f & {"duplicate", "burst"}}

    by_product = collections.Counter(str(r["modelId"]) for r in rs if r["commentId"] in flagged)
    names = {}
    g = ROOT / "data" / "real_graph.json"
    if g.exists():
        names = {k: v["name"] for k, v in json.loads(g.read_text())["products"].items()}
    n_reviews = collections.Counter(str(r["modelId"]) for r in rs)

    star = lambda r: float(str(r.get("score")) in ("4", "5"))  # noqa: E731
    cps = [r for r in rs if r["source"] == "cellphones"]
    fl = [star(r) for r in rs if r["commentId"] in flagged]
    ok = [star(r) for r in rs if r["commentId"] not in flagged]
    cache = {}
    cp = ROOT / "data" / "real_absa_cache.jsonl"
    if cp.exists():
        for line in open(cp):
            d = json.loads(line)
            cache[str(d["commentId"])] = d["absa"]
    RANKED = ("BATTERY", "CAMERA", "PERFORMANCE", "SCREEN")

    def opinions(rows):   # one 0/1 per positive/negative aspect opinion on a ranked aspect
        return [float(lab == "Positive") for r in rows for a, (lab, _) in cache.get(str(r["commentId"]), {}).items()
                if a in RANKED and lab in ("Positive", "Negative")]
    ver = opinions([r for r in cps if r["commentId"] not in unverified])
    unv = opinions([r for r in cps if r["commentId"] in unverified])
    stats = {
        "reviews": len(rs),
        "flagged": len(flagged),
        "flags": dict(collections.Counter(f for fs in flags.values() for f in fs)),
        "burst_days": n_burst_days,
        "duplicate_texts": sum(1 for t, gr in texts.items() if len(gr) >= 2), "duplicate_kind": dict(dup_kind),
        "flagged_by_source": dict(collections.Counter(r["source"] for r in rs if r["commentId"] in flagged)),
        "top_products": [{"product": names.get(k, k), "flagged": v, "reviews": n_reviews[k]} for k, v in by_product.most_common(8)],
        "cps_unverified": len(unverified & {r["commentId"] for r in cps}), "cps_reviews": len(cps),
        "positive_star_share": {
            "flagged": round(float(np.mean(fl)), 3) if fl else None, "not_flagged": round(float(np.mean(ok)), 3),
            "cps_star_values": dict(collections.Counter(str(r.get("score")) for r in cps))},
        "positive_aspect_opinion_share": {
            "cps_verified": [round(float(np.mean(ver)), 3), len(ver)], "cps_unverified": [round(float(np.mean(unv)), 3), len(unv)],
            "unverified_minus_verified": boot_diff(unv, ver)},
    }
    # what spam does to a star-rating ranking (phones with >= 10 reviews)
    def star_rank(rows):
        by = collections.defaultdict(list)
        for r in rows:
            if str(r.get("score")).isdigit():
                by[str(r["modelId"])].append(int(r["score"]))
        keep = {k: float(np.mean(v)) for k, v in by.items() if len(v) >= 10}
        return {k: i + 1 for i, k in enumerate(sorted(keep, key=lambda k: -keep[k]))}
    before, after = star_rank(rs), star_rank([r for r in rs if r["commentId"] not in flagged])
    shifts = sorted(((names.get(k, k), before[k], after[k]) for k in before if k in after and before[k] != after[k]),
                    key=lambda x: -abs(x[1] - x[2]))
    stats["star_ranking"] = {"phones": len(before), "phones_after": len(after), "moved": len(shifts),
                             "largest_shifts": [{"product": n, "rank_before": b, "rank_after": a} for n, b, a in shifts[:5]]}
    (ROOT / "results" / "opinion_spam.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    (ROOT / "results" / "spam_flags.json").write_text(json.dumps(sorted(str(x) for x in flagged)))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
