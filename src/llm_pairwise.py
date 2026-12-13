"""LLM pairwise judge: comparisons between two phones built from what the press says about each phone separately.

Only 7 comparisons extracted from press articles join two ranked phones on a ranked aspect, too few to choose the
price-relativity gamma of EDR on held-out data. Here an LLM reads the press sentences about phone A and about phone B
(attributed by src/expert_sentiment.py: about exactly one catalogue phone, non-comparative) and answers which phone is
better on the aspect, or that the text cannot tell. The press is EDR's absolute judge, so these comparisons may referee gamma.

Leakage control: the evaluation targets are spec-sheet proxies, so names, brands, prices, every number, chip names and
brand-specific features are masked ("anonymised"); the "named" variant keeps them to measure how much the model relies
on its own knowledge instead of the text.

Prompt variants (in-context learning): zero-shot, few-shot (three invented examples), three-hop chain of thought
(what the text says about A on the aspect, then about B, then the verdict), each asked in both orders (A, B) and (B, A).
A pointwise baseline asks for a 1-5 score per phone from the same evidence.

  python src/llm_pairwise.py build   → data/llm_pairwise_prompts.jsonl (quotes press text: git-ignored)
  modal run src/modal_llm.py         → results/llm_pairwise_raw.jsonl (git-ignored)
  python src/llm_pairwise.py score   → results/llm_pairwise_comps_<variant>.jsonl (no text), results/llm_pairwise_stats.json
"""
import argparse
import collections
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

ASPECTS = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]
ASPECT_VI = {"BATTERY": "pin (thời lượng pin, sạc)", "CAMERA": "camera (chất lượng ảnh, video)",
             "PERFORMANCE": "hiệu năng (tốc độ, chơi game, nhiệt độ)", "SCREEN": "màn hình (độ sáng, hiển thị, màu sắc)"}
KW = {"BATTERY": r"\bpin\b|sạc|mah|thời lượng|thời gian sử dụng|dung lượng pin",
      "CAMERA": r"camera|\bảnh\b|chụp|quay|zoom|ống kính|cảm biến|selfie|video|tele|góc rộng",
      "PERFORMANCE": r"chip|hiệu năng|game|mượt|giật|\blag\b|nóng|nhiệt|xử lý|snapdragon|dimensity|exynos|tensor|bionic|\bram\b|antutu|geekbench|tản nhiệt",
      "SCREEN": r"màn hình|hiển thị|độ sáng|nits|tần số quét|oled|amoled|ltpo|độ phân giải|viền"}
MAX_SENTS = 8
VARIANTS = ["zero", "few", "cot"]          # anonymised; "named" = cot with names and numbers kept

BRANDS = (r"apple|iphone|ipad|samsung|galaxy|xiaomi|redmi|poco|oppo|vivo|iqoo|realme|honor|huawei|motorola|moto|nokia|google|"
          r"pixel|tecno|infinix|nubia|zte|sony|xperia|asus|rog|oneplus|nothing|benco|itel|masstel|tcl|meizu|lenovo|"
          r"zeiss|leica|hasselblad")
FEATURES = (r"dynamic island|s pen|galaxy ai|apple intelligence|hyperos|miui|one ui|oneui|ios|android|coloros|funtouch|"
            r"originos|magicos|realme ui|face id|touch id|camera control|action button|nút tác vụ|liquid glass|"
            r"snapdragon|dimensity|exynos|tensor|bionic|helio|unisoc|kirin|apple a\d+|a\d+\s?pro|m\d\b|xring|promotion|"
            r"macbook|mac|watch|airpods|imac|ipad|airdrop|icloud|magsafe|super retina|xdr|leica|zeiss|hasselblad|"
            r"pro max|pro motion|always-on|bixby|gemini|circle to search|ultra|li jie|lu weibing|tim cook")
NUM = r"\d+(?:[.,]\d+)*"


TIER = r"(?:\s+(?:pro|max|plus|ultra|lite|mini|fe|neo|edge|prime|5g|4g))*"


def anonymise(text, own, others=()):
    """Mask phone names (own phone → 'máy này', other phones → 'máy khác', with tier words), brands, chips,
    brand features and every number."""
    t = text
    for n in sorted(own, key=len, reverse=True):
        t = re.sub(re.escape(n) + TIER, "máy này", t, flags=re.I)
    for n in sorted(set(others) - set(own), key=len, reverse=True):
        t = re.sub(re.escape(n) + TIER, "máy khác", t, flags=re.I)
    t = re.sub(rf"\b(?:{FEATURES})\b", "[tính năng]", t, flags=re.I)
    t = re.sub(rf"\b(?:{BRANDS})\b(?:\s+[\w+]*\d[\w+]*)?(?:\s+(?:pro|plus|ultra|max|lite|mini|fe|neo|edge|fold|flip)\b)*",
               "[hãng]", t, flags=re.I)
    t = re.sub(r"\b[a-z]{0,3}\d+[a-z]*\b", "[số]", t, flags=re.I)  # model numbers like S25, A56, 15C, 6000mAh
    t = re.sub(NUM, "[số]", t)
    t = re.sub(r"(?:\[số\]\s*){2,}", "[số] ", t)
    return t


def name_variants(name):
    """Ways a phone is written in press text: full name, without brand, without '5G'."""
    n = name.lower()
    out = {n, re.sub(r"\s*5g$", "", n)}
    parts = n.split()
    if len(parts) > 1:
        out |= {" ".join(parts[1:]), re.sub(r"\s*5g$", "", " ".join(parts[1:]))}
    return {x for x in out if len(x) >= 3}


SYS = ("Bạn là chuyên gia đánh giá điện thoại. Bạn chỉ được dựa vào các câu trích từ báo công nghệ được cung cấp, "
       "không dùng hiểu biết riêng về sản phẩm. Trả lời bằng JSON.")


def evidence_block(label, sents):
    return f"Máy {label}:\n" + "\n".join(f"- {s}" for s in sents)


FEW_SHOT = [  # invented examples (not from the data)
    ("pin", ["Viên pin cho thời gian sử dụng gần hai ngày với tác vụ thông thường.", "Sạc đầy mất khá lâu."],
     ["Máy nhanh hết pin khi chơi game, chỉ trụ được nửa ngày."], "A"),
    ("camera", ["Máy có ba camera sau."], ["Ảnh chụp đêm nhiều chi tiết, ít nhiễu, màu sắc tự nhiên."], "B"),
    ("màn hình", ["Màn hình sáng rõ ngoài trời."], ["Màn hình hiển thị sắc nét, dễ đọc dưới nắng."], "tie"),
]


def prompt(aspect, ev_a, ev_b, variant):
    asp = ASPECT_VI[aspect]
    task = (f"Dựa vào các câu trích dưới đây, máy nào tốt hơn về {asp}? "
            "Chỉ tính các nhận xét đánh giá chất lượng, bỏ qua câu chỉ liệt kê thông số hay tin tức. "
            "Nếu văn bản không đủ để so sánh thì trả lời \"unknown\"; nếu ngang nhau thì \"tie\".")
    body = f"{evidence_block('A', ev_a)}\n\n{evidence_block('B', ev_b)}"
    if variant == "cot" or variant == "named":
        fmt = ('Suy luận ba bước rồi trả lời JSON: {"A": "<văn bản nói gì về ' + asp + ' của máy A>", '
               '"B": "<văn bản nói gì về ' + asp + ' của máy B>", "winner": "A" | "B" | "tie" | "unknown"}')
    else:
        fmt = 'Trả lời JSON: {"winner": "A" | "B" | "tie" | "unknown"}'
    msgs = [{"role": "system", "content": SYS}]
    if variant == "few":
        for asp_ex, ea, eb, w in FEW_SHOT:
            msgs.append({"role": "user", "content": f"Máy nào tốt hơn về {asp_ex}?\n\n{evidence_block('A', ea)}\n\n{evidence_block('B', eb)}\n\n"
                                                    'Trả lời JSON: {"winner": "A" | "B" | "tie" | "unknown"}'})
            msgs.append({"role": "assistant", "content": json.dumps({"winner": w})})
    msgs.append({"role": "user", "content": f"{task}\n\n{body}\n\n{fmt}"})
    return msgs


def pointwise_prompt(aspect, ev):
    asp = ASPECT_VI[aspect]
    return [{"role": "system", "content": SYS},
            {"role": "user", "content": f"Dựa vào các câu trích dưới đây, chấm {asp} của máy từ 1 (rất kém) đến 5 (rất tốt). "
                                        "Chỉ tính các nhận xét đánh giá chất lượng, bỏ qua câu chỉ liệt kê thông số hay tin tức. "
                                        "Nếu văn bản không nói gì về chất lượng của khía cạnh này thì score là null.\n\n"
                                        f"{evidence_block('X', ev)}\n\n"
                                        'Suy luận rồi trả lời JSON: {"summary": "<văn bản nói gì>", "score": 1 | 2 | 3 | 4 | 5 | null}'}]


def build():
    from expert_sentiment import collect
    from real_rank import load
    _, prods, _, _, _ = load(10)
    sents, _, _, _ = collect()
    by = collections.defaultdict(list)
    for s in sents:
        if s["modelId"] not in prods:
            continue
        for a in ASPECTS:
            if re.search(KW[a], s["content"], re.I):
                by[(s["modelId"], a)].append(s["content"])
    names = {k: name_variants(v["name"]) for k, v in prods.items()}
    all_names = set().union(*names.values())
    ev, ev_named = {}, {}
    for (p, a), ss in by.items():
        ss = list(dict.fromkeys(ss))
        ss.sort(key=lambda x: -len(x))                       # longer sentences carry more judgement; deterministic
        ss = ss[:MAX_SENTS]
        ev_named[(p, a)] = ss
        ev[(p, a)] = [anonymise(x, names[p], all_names) for x in ss]
    rows, stats = [], {"phones": len(prods), "phones_with_evidence": {}, "pairs": {}}
    for a in ASPECTS:
        ph = sorted(p for p in prods if (p, a) in ev)
        stats["phones_with_evidence"][a] = len(ph)
        pairs = list(itertools.combinations(ph, 2))
        stats["pairs"][a] = len(pairs)
        for p, q in pairs:
            for order in ("ab", "ba"):
                x, y = (p, q) if order == "ab" else (q, p)
                for v in VARIANTS + ["named"]:
                    if v == "named":
                        ea = [f"(Máy A là {prods[x]['name']}) "] + ev_named[(x, a)]
                        eb = [f"(Máy B là {prods[y]['name']}) "] + ev_named[(y, a)]
                    else:
                        ea, eb = ev[(x, a)], ev[(y, a)]
                    rows.append({"id": f"{a}|{p}|{q}|{order}|{v}", "aspect": a, "p": p, "q": q, "order": order, "variant": v,
                                 "messages": prompt(a, ea, eb, v)})
        for p in ph:
            rows.append({"id": f"{a}|{p}|point", "aspect": a, "p": p, "variant": "point", "messages": pointwise_prompt(a, ev[(p, a)])})
    out = ROOT / "data" / "llm_pairwise_prompts.jsonl"
    with open(out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    stats["prompts"] = dict(collections.Counter(r["variant"] for r in rows))
    stats["sentences_per_phone_aspect"] = {a: float(np.mean([len(ev[k]) for k in ev if k[1] == a])) for a in ASPECTS}
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    print(f"wrote {out} ({len(rows)} prompts)")
    # a few anonymised examples for a manual leakage check
    for k in list(ev)[:3]:
        print(k, ev[k][:2])


def parse(raw, key="winner"):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0)).get(key)
    except Exception:
        w = re.search(rf'"{key}"\s*:\s*"?([A-Za-z0-9]+)"?', m.group(0))
        return w.group(1) if w else None


def one_coin_ds(labels, n_iter=200):
    """Dawid-Skene with one accuracy per annotator on binary direction items. labels: {item: {annotator: 0/1}}.
    Returns (posterior P(direction = 1) per item, accuracy per annotator)."""
    anns = sorted({j for v in labels.values() for j in v})
    acc = {j: 0.8 for j in anns}
    prior = 0.5
    post = {}
    for _ in range(n_iter):
        for i, v in labels.items():
            l1, l0 = np.log(prior), np.log(1 - prior)
            for j, y in v.items():
                l1 += np.log(acc[j] if y == 1 else 1 - acc[j])
                l0 += np.log(acc[j] if y == 0 else 1 - acc[j])
            post[i] = 1 / (1 + np.exp(l0 - l1))
        for j in anns:
            num = sum(post[i] if v[j] == 1 else 1 - post[i] for i, v in labels.items() if j in v)
            den = sum(1 for v in labels.values() if j in v)
            acc[j] = float(np.clip((num + 1) / (den + 2), 0.501, 0.999))
        prior = float(np.clip(np.mean(list(post.values())), 0.05, 0.95))
    return post, acc


def score():
    raw = {}
    for line in open(ROOT / "results" / "llm_pairwise_raw.jsonl"):
        r = json.loads(line)
        raw[r["id"]] = r["output"]
    verdict = collections.defaultdict(dict)          # (aspect, p, q) -> {(variant, order): 'p'|'q'|'tie'|'unknown'|None}
    point = {}
    for i, out in raw.items():
        parts = i.split("|")
        if parts[-1] == "point":
            s = parse(out, "score")
            try:
                point[(parts[0], parts[1])] = float(s) if s not in (None, "null") else None
            except (TypeError, ValueError):
                point[(parts[0], parts[1])] = None
            continue
        a, p, q, order, v = parts
        w = (parse(out) or "").strip().upper()
        first, second = (p, q) if order == "ab" else (q, p)
        verdict[(a, p, q)][(v, order)] = first if w == "A" else second if w == "B" else w.lower() if w in ("TIE", "UNKNOWN") else None
    stats = {"pairs": len(verdict), "variants": {}}
    all_v = VARIANTS + ["named"]
    # Dawid-Skene over the anonymised prompts x orders (6 annotators) on items where at least one gives a direction
    lab = {}
    for key, d in verdict.items():
        a, p, q = key
        v = {f"{vv}/{o}": (1 if d.get((vv, o)) == p else 0) for vv in VARIANTS for o in ("ab", "ba") if d.get((vv, o)) in (p, q)}
        if v:
            lab[key] = v
    post, acc = one_coin_ds(lab)
    stats["ds_accuracy"] = {k: round(v, 3) for k, v in acc.items()}
    for v in all_v:
        comps, n_dir, n_cons, n_incons, n_parse = [], 0, 0, 0, 0
        for (a, p, q), d in verdict.items():
            x, y = d.get((v, "ab")), d.get((v, "ba"))
            n_parse += (x is not None) + (y is not None)
            dirs = [z for z in (x, y) if z in (p, q)]
            if len(dirs) == 2 and dirs[0] != dirs[1]:
                n_incons += 1
            if len(dirs) == 2 and dirs[0] == dirs[1]:
                n_cons += 1
                w = dirs[0]
                comps.append({"winner": w, "loser": q if w == p else p, "aspect": a, "type": "better", "conf": 1.0,
                              "source": "llm_pairwise", "url": "llm:" + hashlib.md5(f"{a}|{p}|{q}".encode()).hexdigest()[:12]})
            n_dir += len(dirs) > 0
        if v in VARIANTS:   # error rate of a consistent verdict of this prompt: both orders wrong
            e = 1 - np.mean([acc[f"{v}/ab"], acc[f"{v}/ba"]])
            eps = float(e * e / (e * e + (1 - e) * (1 - e)))
        else:               # named variant: no DS estimate (it sees the names); use the chain-of-thought value
            e = 1 - np.mean([acc["cot/ab"], acc["cot/ba"]])
            eps = float(e * e / (e * e + (1 - e) * (1 - e)))
        for c in comps:
            c["eps"] = round(eps, 3)
        with open(ROOT / "results" / f"llm_pairwise_comps_{v}.jsonl", "w") as f:
            f.writelines(json.dumps(c) + "\n" for c in comps)
        stats["variants"][v] = {"parsed_answers": n_parse, "pairs_with_a_direction": n_dir, "consistent_both_orders": n_cons,
                                "inconsistent_orders": n_incons,
                                "position_inconsistency": round(n_incons / max(1, n_cons + n_incons), 3),
                                "comparisons": len(comps), "eps": round(eps, 3),
                                "by_aspect": dict(collections.Counter(c["aspect"] for c in comps))}
    pts = {f"{a}|{p}": s for (a, p), s in point.items()}
    (ROOT / "results" / "llm_pointwise_scores.json").write_text(json.dumps(pts))
    stats["pointwise_scored"] = sum(s is not None for s in point.values())
    stats["pointwise_total"] = len(point)
    (ROOT / "results" / "llm_pairwise_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "score"])
    a = ap.parse_args()
    build() if a.cmd == "build" else score()
