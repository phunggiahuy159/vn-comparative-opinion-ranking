"""Human gold set for comparative extraction: annotation sheets and conversion to the scorer's format.

  make   writes one blank sheet per annotator over the 364 silver sentences (data/silver_sample.jsonl):
         data/gold_sheet_<annotator>.csv  (git-ignored: it quotes review and article text)
  load   reads the filled sheets, reports inter-annotator agreement, and writes the adjudicated gold labels to
         results/gold_comparisons.jsonl  ({"id", "llm_tuples": [{subject, object, aspect, label}]}, no sentence text),
         which src/extractor_agreement.py accepts as --ref

Guidelines: docs/annotation_guidelines.md. With two annotators, disagreements are resolved by a third pass: fill the
column "final" in either sheet ("A" or "B" = take that annotator's row; empty = rows agree).

Usage:
  .venv/bin/python src/gold_kit.py make --annotators A B
  .venv/bin/python src/gold_kit.py load --sheets data/gold_sheet_A.csv data/gold_sheet_B.csv
  .venv/bin/python src/extractor_agreement.py --ref results/gold_comparisons.jsonl --out results/extractor_gold.json \
      --sys rules=data/silver_sample.jsonl:rule_tuples 3B=results/silver_3b.jsonl 7B=results/silver_7b.jsonl 14B=results/silver_14b.jsonl
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SLOTS = 3
LABELS = {"COM+", "COM-", "EQL"}
ASPECTS = {"SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE", "STORAGE", "DESIGN", "PRICE", "GENERAL", "SER&ACC"}
COLS = ["id", "source", "sentence"] + [f"c{k}_{f}" for k in range(1, SLOTS + 1) for f in ("subject", "object", "aspect", "label")] \
       + ["note", "final"]


def make(annotators):
    rows = [json.loads(l) for l in open(ROOT / "data" / "silver_sample.jsonl")]
    for a in annotators:
        p = ROOT / "data" / f"gold_sheet_{a}.csv"
        if p.exists():
            raise SystemExit(f"{p} exists; not overwriting an annotator's work")
        with open(p, "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig so Excel shows Vietnamese correctly
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            for r in rows:
                w.writerow({"id": r["id"], "source": r.get("source", ""), "sentence": r["comment"]})
        print("wrote", p, len(rows), "rows")


def read(path):
    out, bad = {}, []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        tuples = []
        for k in range(1, SLOTS + 1):
            lab = (r.get(f"c{k}_label") or "").strip().upper()
            if not lab:
                continue
            subj, obj = (r.get(f"c{k}_subject") or "").strip(), (r.get(f"c{k}_object") or "").strip()
            asp = (r.get(f"c{k}_aspect") or "GENERAL").strip().upper()
            if lab not in LABELS or not obj or asp not in ASPECTS:
                bad.append((r["id"], k, lab, asp))
                continue
            tuples.append({"subject": subj or "THIS", "object": obj, "aspect": asp, "label": lab})
        out[r["id"]] = {"tuples": tuples, "final": (r.get("final") or "").strip().upper()}
    if bad:
        print(f"{path}: {len(bad)} slots skipped (label must be COM+/COM-/EQL with an object; aspect from the list):", bad[:10])
    return out


def kappa(a, b):
    """Cohen's kappa for the binary 'sentence contains a pairwise comparison' decision."""
    ids = sorted(set(a) & set(b))
    x = [bool(a[i]["tuples"]) for i in ids]
    y = [bool(b[i]["tuples"]) for i in ids]
    n = len(ids)
    po = sum(u == v for u, v in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0, n


def load(sheets):
    S = [read(p) for p in sheets]
    gold, unresolved = {}, []
    if len(S) == 1:
        gold = {i: v["tuples"] for i, v in S[0].items()}
    else:
        a, b = S[0], S[1]
        k, n = kappa(a, b)
        print(f"Cohen's kappa (comparison present?) over {n} sentences: {k}")
        same = lambda u, v: sorted((t["subject"].lower(), t["object"].lower(), t["label"]) for t in u) == \
            sorted((t["subject"].lower(), t["object"].lower(), t["label"]) for t in v)  # noqa: E731
        for i in a:
            fa, fb = a[i]["final"] or b.get(i, {}).get("final", ""), None
            if i not in b or same(a[i]["tuples"], b[i]["tuples"]):
                gold[i] = a[i]["tuples"]
            elif fa in ("A", "B"):
                gold[i] = (a if fa == "A" else b)[i]["tuples"]
            else:
                unresolved.append(i)
        print(f"agree on {len(gold)} sentences; {len(unresolved)} need adjudication (fill 'final' with A or B):", unresolved[:15])
    out = ROOT / "results" / "gold_comparisons.jsonl"
    with open(out, "w") as f:
        for i, t in gold.items():
            f.write(json.dumps({"id": i, "llm_tuples": t}, ensure_ascii=False) + "\n")
    print("wrote", out, len(gold), "sentences,", sum(len(t) for t in gold.values()), "pairwise comparisons")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--annotators", nargs="+", default=["A", "B"])
    lo = sub.add_parser("load"); lo.add_argument("--sheets", nargs="+", required=True)
    a = ap.parse_args()
    make(a.annotators) if a.cmd == "make" else load(a.sheets)
