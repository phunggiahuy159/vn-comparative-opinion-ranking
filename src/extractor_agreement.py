"""Agreement of comparative extractors with a stronger reference annotator (silver standard), and their direction-error rate ε.

Until a human gold set (or VCOM) is available, a larger LLM (Qwen2.5-14B-Instruct) labels a fixed sample of sentences and the
rule extractor and the smaller LLMs are scored against it. This measures agreement, not accuracy: errors shared with the
reference are invisible.

Per extractor:
  sentence F1   - does the sentence contain at least one pairwise comparison (COM+, COM-, EQL)?
  pair P/R/F1   - pairwise tuples matched to reference tuples by their unordered entity pair (lenient string match)
  ε (direction) - among matched pairs where both say COM+/COM-, the share whose implied winner differs
                  (this is the ε of the noisy Bradley-Terry model and the x-axis of the break-even figure)

Usage: python src/extractor_agreement.py --ref results/silver_ref_14b.jsonl \
           --sys rules=results/silver_ref_14b.jsonl:rule_tuples 7B=results/llm_tuples.jsonl ...
Output: results/extractor_agreement.json
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIR = ("COM+", "COM-", "EQL")
IMPLICIT = {"", "this", "none", "null", "máy này", "máy", "nó", "điện thoại này", "sản phẩm"}


def norm(s):
    s = re.sub(r"^\[bài viết về:[^\]]*\]\s*", "", str(s or "").lower())
    s = re.sub(r"[^\w\s+]", " ", s)
    s = " ".join(s.split())
    return "this" if s in IMPLICIT else s


def same(a, b):
    if a == b:
        return True
    if a == "this" or b == "this":
        return False
    ta, tb = set(a.split()), set(b.split())
    return a in b or b in a or len(ta & tb) / max(1, len(ta | tb)) >= 0.5


def pairs(tuples):
    out = []
    for t in tuples or []:
        if t.get("label") in PAIR and t.get("object"):
            out.append((norm(t.get("subject")), norm(t["object"]), t["label"]))
    return out


def winner_is_subject(lab):
    return lab in ("COM+", "EQL")


def score(sys_rows, ref_rows):
    ids = [i for i in ref_rows if i in sys_rows]
    tp_s = fp_s = fn_s = 0
    tp = fp = fn = 0
    dir_n = dir_err = lab_mis = 0
    for i in ids:
        R, S = pairs(ref_rows[i]), pairs(sys_rows[i])
        tp_s += bool(R) and bool(S); fp_s += (not R) and bool(S); fn_s += bool(R) and not S
        used = set()
        for s_ in S:
            m = None
            for k, r in enumerate(R):
                if k in used:
                    continue
                if (same(s_[0], r[0]) and same(s_[1], r[1])) or (same(s_[0], r[1]) and same(s_[1], r[0])):
                    m = k; break
            if m is None:
                fp += 1; continue
            used.add(m); tp += 1
            r = R[m]
            if s_[2] == "EQL" or r[2] == "EQL":
                lab_mis += s_[2] != r[2]
                continue
            flipped = not (same(s_[0], r[0]) and same(s_[1], r[1]))  # entities matched in swapped order
            sys_w = winner_is_subject(s_[2]) != flipped
            dir_n += 1; dir_err += sys_w != winner_is_subject(r[2])
        fn += len(R) - len(used)
    f1 = lambda tp, fp, fn: 2 * tp / max(1, 2 * tp + fp + fn)
    return {"n_sentences": len(ids), "sentence_F1": round(f1(tp_s, fp_s, fn_s), 3),
            "pair_P": round(tp / max(1, tp + fp), 3), "pair_R": round(tp / max(1, tp + fn), 3), "pair_F1": round(f1(tp, fp, fn), 3),
            "direction_pairs": dir_n, "epsilon": round(dir_err / dir_n, 3) if dir_n else None,
            "eql_label_mismatch": lab_mis}


def load(spec):
    path, _, field = spec.partition(":")
    field = field or "llm_tuples"
    return {str(r["id"]): r.get(field) or [] for r in map(json.loads, open(ROOT / path))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sys", nargs="+", required=True, help="name=path[:field]")
    ap.add_argument("--out", default="results/extractor_agreement.json")
    ap.add_argument("--expert_prefix", default="vne-", help="ids of expert-article sentences (scored separately as well)")
    args = ap.parse_args()
    ref = load(args.ref)
    res = {"reference": args.ref, "n_reference_sentences": len(ref),
           "reference_pairwise_tuples": sum(len(pairs(v)) for v in ref.values()), "systems": {}}
    for s in args.sys:
        name, spec = s.split("=", 1)
        sys_rows = load(spec)
        res["systems"][name] = score(sys_rows, ref)
        for part, keep in (("buyer", lambda i: not i.startswith(args.expert_prefix)), ("expert", lambda i: i.startswith(args.expert_prefix))):
            res["systems"][name][part] = score({i: v for i, v in sys_rows.items() if keep(i)}, {i: v for i, v in ref.items() if keep(i)})
        print(name, res["systems"][name])
    (ROOT / args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
