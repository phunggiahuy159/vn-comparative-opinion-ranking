"""Human gold set for comparative extraction: annotation sheets and conversion to the scorer's format.

  make   writes one blank sheet per annotator over the 364 silver sentences (data/silver_sample.jsonl):
         data/gold_sheet_<annotator>.csv  (git-ignored: it quotes review and article text)
  load   reads the filled sheets, reports inter-annotator agreement, and writes the adjudicated gold labels to
         results/gold_comparisons.jsonl  ({"id", "llm_tuples": [{subject, object, aspect, label}]}, no sentence text),
         which src/extractor_agreement.py accepts as --ref

Guidelines: docs/annotation_guidelines.md. Two annotators agree on a sentence when they give the same comparisons as
(unordered pair, aspect, winner) records, matched one-to-one. Disagreements are resolved by a third pass: fill the column
"final" in either sheet ("A" or "B" = take that annotator's row). Until every disagreement is resolved, the output is
results/gold_comparisons_draft.jsonl, not the gold file. Agreement on whether a sentence holds a comparison (Cohen's κ) is
reported separately from exact agreement on aspect and winner (results/gold_agreement.json).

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
SLOTS = 5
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


def read(path, expected_ids):
    """Read one filled sheet. Stops with a list of problems (unknown, missing or duplicate ids; a slot with a label but an
    invalid aspect or no object) instead of silently skipping them."""
    out, bad, dup = {}, [], []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        i = (r.get("id") or "").strip()
        if i in out:
            dup.append(i)
        tuples = []
        k = 1
        while f"c{k}_label" in r:
            lab = (r.get(f"c{k}_label") or "").strip().upper()
            subj, obj = (r.get(f"c{k}_subject") or "").strip(), (r.get(f"c{k}_object") or "").strip()
            asp = (r.get(f"c{k}_aspect") or "").strip().upper()
            if lab or obj or asp:
                if lab not in LABELS or not obj or asp not in ASPECTS:
                    bad.append((i, k, lab, obj, asp))
                else:
                    tuples.append({"subject": subj or "THIS", "object": obj, "aspect": asp, "label": lab})
            k += 1
        out[i] = {"tuples": tuples, "final": (r.get("final") or "").strip().upper()}
    missing, unknown = sorted(set(expected_ids) - set(out)), sorted(set(out) - set(expected_ids))
    if bad or dup or missing or unknown:
        raise SystemExit(f"{path}: {len(bad)} invalid slots {bad[:8]}; duplicate ids {dup[:8]}; missing ids {missing[:8]}; "
                         f"unknown ids {unknown[:8]}. Label must be COM+/COM-/EQL with an object and an aspect from the list.")
    return out


def key_set(tuples):
    """Comparisons of one sentence as a multiset of (unordered pair, aspect, winner-or-EQL), names normalised."""
    from extractor_agreement import norm, outcome
    return sorted(outcome((norm(t["subject"]), norm(t["object"]), t["label"], t["aspect"])) for t in tuples)


def kappa(x, y):
    n = len(x)
    po = sum(u == v for u, v in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def load(sheets, allow_partial=False):
    ids = [json.loads(l)["id"] for l in open(ROOT / "data" / "silver_sample.jsonl")]
    S = [read(p, ids) for p in sheets]
    gold, unresolved, report = {}, [], {"sentences": len(ids), "annotators": len(S)}
    if len(S) == 1:
        gold = {i: S[0][i]["tuples"] for i in ids}
    else:
        a, b = S[0], S[1]
        pres_a, pres_b = [bool(a[i]["tuples"]) for i in ids], [bool(b[i]["tuples"]) for i in ids]
        both = [i for i in ids if a[i]["tuples"] and b[i]["tuples"]]
        report.update({"kappa_presence": kappa(pres_a, pres_b),
                       "both_with_comparisons": len(both),
                       "exact_agreement_given_both": round(sum(key_set(a[i]["tuples"]) == key_set(b[i]["tuples"]) for i in both)
                                                           / max(len(both), 1), 3)})
        for i in ids:
            fin = a[i]["final"] or b[i]["final"]
            if key_set(a[i]["tuples"]) == key_set(b[i]["tuples"]):
                gold[i] = a[i]["tuples"]
            elif fin in ("A", "B"):
                gold[i] = (a if fin == "A" else b)[i]["tuples"]
            else:
                unresolved.append(i)
        report["adjudicated"] = sum(1 for i in ids if (a[i]["final"] or b[i]["final"]) in ("A", "B"))
    report["unresolved"] = len(unresolved)
    print(json.dumps(report, indent=1))
    (ROOT / "results" / "gold_agreement.json").write_text(json.dumps(report, indent=1))
    final = not unresolved
    out = ROOT / "results" / ("gold_comparisons.jsonl" if final else "gold_comparisons_draft.jsonl")
    if not final and not allow_partial:
        print(f"{len(unresolved)} sentences need adjudication (fill 'final' with A or B):", unresolved[:15])
    with open(out, "w") as f:
        for i in ids:
            if i in gold:
                f.write(json.dumps({"id": i, "llm_tuples": gold[i]}, ensure_ascii=False) + "\n")
    print("wrote", out, len(gold), "sentences,", sum(len(t) for t in gold.values()), "pairwise comparisons",
          "" if final else "(draft: not the final gold file until every disagreement is adjudicated)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("--annotators", nargs="+", default=["A", "B"])
    lo = sub.add_parser("load"); lo.add_argument("--sheets", nargs="+", required=True)
    lo.add_argument("--allow_partial", action="store_true")
    a = ap.parse_args()
    make(a.annotators) if a.cmd == "make" else load(a.sheets, a.allow_partial)
