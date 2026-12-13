"""Crawl expert phone articles from GenK (genk.vn) — a second head-to-head comparison source next to VnExpress.

genk.vn/robots.txt allows all crawlers. Article URLs come from GenK's dated sitemaps (StaticSitemaps/sitemaps-Y-M-D1-D2.xml);
we keep 2025–2026 articles whose slug names a phone (brand or model) and looks like a review or comparison.
5 s between article requests; only title, publication date and body text are stored.

Output: data/genk_urls.txt (all sitemap URLs), data/genk_articles.jsonl
Usage : .venv/bin/python src/crawl_genk.py [--years 2025 2026] [--max 1500]
"""
import argparse
import html as H
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
UA = {"user-agent": "Mozilla/5.0 (academic crawler; HUST IT4868 course project; 1 req / 5 s)"}
RANGES = ["1-5", "6-10", "11-15", "16-20", "21-25", "26-28", "26-29", "26-30", "26-31"]
BRAND = re.compile(r"iphone|galaxy|samsung|xiaomi|redmi|poco|oppo|vivo|realme|pixel|honor|huawei|nokia|motorola|nubia|"
                   r"tecno|infinix|find-x|reno|oneplus|nothing-phone", re.I)
# slug words that signal evaluative / comparative content (not leaks, deals or rumours only)
EVAL = re.compile(r"so-sanh|-vs-|danh-gia|tren-tay|trai-nghiem|hon-|vuot|thua|doi-thu|camera|pin-|man-hinh|hieu-nang|"
                  r"chup|test|benchmark|nen-mua|tot-nhat|dang-mua", re.I)


def get(url, delay=5):
    time.sleep(delay)
    try:
        r = requests.get(url, headers=UA, timeout=30)
        return r.text if r.status_code == 200 else None
    except requests.RequestException:
        return None


def url_date(u):
    """yyyymmdd from a GenK article id: '…-20250112134939293.chn' (older) or '…-165260221081336219.chn' (165 + yymmdd…)."""
    d = re.search(r"-(\d{12,})\.chn$", u)
    if not d:
        return "0"
    d = d.group(1)
    return d[:8] if d.startswith("20") else "20" + d[3:9]


def sitemap_urls(years):
    out = []
    for y in years:
        for m in range(1, 13):
            for r in RANGES:
                x = get(f"https://genk.vn/StaticSitemaps/sitemaps-{y}-{m}-{r}.xml", delay=5)
                if x:
                    out += re.findall(r"<loc>([^<]+)</loc>", x)
    return list(dict.fromkeys(out))


def article(url):
    h = get(url)
    if not h:
        return None
    title = re.search(r'<h1 class="kbwc-title"[^>]*>(.*?)</h1>', h, re.S)
    date = re.search(r'"datePublished"\s*:\s*"([^"]+)"', h)
    body = re.search(r'<div class="knc-content detail-content"[^>]*>(.*?)<div class="(?:knc-relate|link-source|kbwcm-|knc-rate)', h, re.S)
    sapo = re.search(r'<h2 class="knc-sapo"[^>]*>(.*?)</h2>', h, re.S)
    clean = lambda s: " ".join(H.unescape(re.sub(r"<[^>]+>", " ", s)).split())
    paras = re.findall(r"<p[^>]*>(.*?)</p>", body.group(1), re.S) if body else []
    text = "\n".join(t for t in ([clean(sapo.group(1))] if sapo else []) + [clean(p) for p in paras] if t)
    return {"url": url, "title": clean(title.group(1)) if title else "", "date": date.group(1) if date else "", "text": text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", default=["2025", "2026"])
    ap.add_argument("--max", type=int, default=1500)
    args = ap.parse_args()
    up = ROOT / "data" / "genk_urls.txt"
    if not up.exists():
        up.write_text("\n".join(sitemap_urls(args.years)) + "\n")
    urls = list(dict.fromkeys(u for u in up.read_text().split() if u))   # sitemaps overlap: dedupe, keep order
    keep = [u for u in urls if BRAND.search(u.rsplit("/", 1)[-1]) and EVAL.search(u.rsplit("/", 1)[-1])]
    keep.sort(key=lambda u: (0 if re.search(r"so-sanh|-vs-", u) else 1, -int(url_date(u))))  # comparisons first, then newest
    keep = keep[: args.max]
    out_p = ROOT / "data" / "genk_articles.jsonl"
    done = {json.loads(l)["url"] for l in open(out_p)} if out_p.exists() else set()
    todo = [u for u in keep if u not in done]
    print(f"sitemap urls={len(urls)} phone+evaluative={len(keep)} todo={len(todo)}", flush=True)
    fails = 0
    with open(out_p, "a") as f:
        for n, u in enumerate(todo, 1):
            a = article(u)
            if a and a["text"]:
                f.write(json.dumps(a, ensure_ascii=False) + "\n"); f.flush()
            fails = 0 if a else fails + 1
            print(f"[{n}/{len(todo)}] {u.rsplit('/', 1)[-1][:70]} {len(a['text']) if a else 'ERR'}", flush=True)
            if fails >= 10:   # network down or the site refuses us: stop instead of retrying; the crawl resumes later
                print("10 consecutive failures, stopping", flush=True)
                break


if __name__ == "__main__":
    main()
