"""Expert aspect sentiment with an instruction-tuned LLM (Qwen2.5-7B-Instruct), for the press source of EDR-MS.

The ABSA model is trained on buyer comments and transfers poorly to news prose: it labels spec lists, launch news,
rumours and descriptions of sample photos as opinions (e.g. photo contrast as SCREEN). Here the LLM is asked, for a
sentence attributed to one phone, whether the *writer evaluates that phone* on battery / camera / performance / screen,
and with which polarity. Non-evaluative sentences return no opinion.

Input : data/expert_sentences.jsonl  (from: python src/expert_sentiment.py --dump; rows id, phone, sentence, title)
Output: results/llm_expert_aspects.jsonl  rows {id, model, opinions: [{aspect, polarity}], parse_ok}  (no article text)
Runs on Kaggle GPU. Usage: python src/llm_aspect_sentiment.py [--model M --load 4bit --limit N --no_shots]
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llm_extract import load_model

ROOT = Path(__file__).resolve().parent.parent
ASPECTS = ["BATTERY", "CAMERA", "PERFORMANCE", "SCREEN"]

SYSTEM = """You read sentences from Vietnamese technology news articles. Each sentence is about one smartphone, named in the input.
Decide whether the WRITER EVALUATES that phone on these aspects:
- BATTERY: battery life, charging speed.
- CAMERA: photo / video quality, zoom, low-light results, camera features judged by their results.
- PERFORMANCE: speed, smoothness, gaming, heat, chip performance.
- SCREEN: display quality, brightness, colours, refresh rate, outdoor visibility.
Return ONLY JSON: {"opinions": [{"aspect": "BATTERY|CAMERA|PERFORMANCE|SCREEN", "polarity": "positive|negative"}]}
Return {"opinions": []} when the sentence:
- only lists specifications or features without judging them (a number alone is not an opinion),
- reports news, rumours, leaks, prices, launch dates, sales or software updates,
- is about another product, or quotes a person's needs or plans rather than judging the phone,
- describes what a sample photo shows (judging the photo's sharpness, colour or noise is CAMERA, not SCREEN).
Marketing claims stated as fact by the writer ("chip mạnh giúp chơi game mượt") count as evaluations."""

# paraphrased examples written for this prompt (not copied from crawled articles)
SHOTS = [
    ("Điện thoại: Galaxy A57\nCâu: Pin 6.000 mAh của máy dễ dàng trụ hơn một ngày rưỡi, nhưng sạc 25 W khá chậm.",
     {"opinions": [{"aspect": "BATTERY", "polarity": "positive"}, {"aspect": "BATTERY", "polarity": "negative"}]}),
    ("Điện thoại: Find X10\nCâu: Máy dự kiến ra mắt vào tháng 10 với camera chính 200 MP và pin 7.000 mAh.",
     {"opinions": []}),
    ("Điện thoại: Redmi Note 16\nCâu: Ảnh chụp đêm còn nhiễu hạt, chi tiết vùng tối bị bệt, trong khi màn hình OLED hiển thị rực rỡ và đủ sáng ngoài trời.",
     {"opinions": [{"aspect": "CAMERA", "polarity": "negative"}, {"aspect": "SCREEN", "polarity": "positive"}]}),
    ("Điện thoại: iPhone 18\nCâu: Bức ảnh chụp con đường ven biển lúc hoàng hôn, phía xa là những tòa nhà cao tầng.",
     {"opinions": []}),
    ("Điện thoại: Pixel 11\nCâu: Sau 20 phút chơi game nặng, máy nóng lên rõ rệt và bắt đầu giảm khung hình.",
     {"opinions": [{"aspect": "PERFORMANCE", "polarity": "negative"}]}),
]


def build_messages(phone, sentence, shots=True):
    msgs = [{"role": "system", "content": SYSTEM}]
    for q, a in (SHOTS if shots else []):
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}]
    msgs.append({"role": "user", "content": f"Điện thoại: {phone}\nCâu: {sentence}"})
    return msgs


def parse(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = []
    for o in d.get("opinions", []) if isinstance(d, dict) else []:
        if isinstance(o, dict) and o.get("aspect") in ASPECTS and o.get("polarity") in ("positive", "negative"):
            out.append({"aspect": o["aspect"], "polarity": o["polarity"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--load", choices=["auto", "4bit"], default="auto")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--input", default="data/expert_sentences.jsonl")
    ap.add_argument("--output", default="results/llm_expert_aspects.jsonl")
    ap.add_argument("--no_shots", action="store_true", help="zero-shot ablation (same system prompt, no worked examples)")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(ROOT / args.input)]
    if args.limit:
        rows = rows[:args.limit]
    model, used = load_model(args.model, args.load)
    tok = AutoTokenizer.from_pretrained(used.split("|")[0], padding_side="left")
    model.eval()
    print("model:", used, "rows:", len(rows), flush=True)
    out_path = ROOT / args.output
    out_path.parent.mkdir(exist_ok=True)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["sentence"]))
    t0, n_fail = time.time(), 0
    with open(out_path, "w") as f:
        for b in range(0, len(order), args.bs):
            idx = order[b:b + args.bs]
            prompts = [tok.apply_chat_template(build_messages(rows[i]["phone"], rows[i]["sentence"], not args.no_shots), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False) for i in idx]
            enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            for i, raw in zip(idx, tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                ops = parse(raw)
                n_fail += ops is None
                f.write(json.dumps({"id": rows[i]["id"], "model": used, "opinions": ops or [], "parse_ok": ops is not None,
                                    "raw": raw[:200]}) + "\n")
            f.flush()
            print(f"{b + len(idx)}/{len(rows)}  {time.time() - t0:.0f}s  parse_fail={n_fail}", flush=True)
    print("done", out_path)


if __name__ == "__main__":
    main()
