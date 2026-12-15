#!/usr/bin/env python3
"""Build a system-design corpus from openly licensed write-ups with the Firecrawl CLI, and push it to the HF Hub.

  python3 tools/sysdesign_dataset.py --limit 2                               # smoke run
  python3 tools/sysdesign_dataset.py --push <user>/system-design-corpus      # full run, private repo

Only sources whose license allows redistribution are listed. Each row keeps its URL and license.
Scrapes are cached under data/sysdesign/raw, so a rerun spends no credits on pages already fetched.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent / "data" / "sysdesign"
PRIMER = "https://raw.githubusercontent.com/donnemartin/system-design-primer/master"
GITLAB = "https://handbook.gitlab.com/handbook/engineering/architecture/design-documents/"
SOURCES = [
    {"name": "aosa", "license": "CC-BY-3.0", "home": "https://aosabook.org", "map": "https://aosabook.org",
     "keep": r"aosabook\.org/en/(v1|v2|500L|posa)/(?!(index|intro|bib|colophon|preface)\.html)[\w.-]+\.html$"},
    {"name": "gitlab-design-docs", "license": "CC-BY-SA-4.0", "home": GITLAB, "map": GITLAB,
     "search": "design-documents", "keep": r"/architecture/design-documents/[\w-]+/?$"},
    {"name": "system-design-primer", "license": "CC-BY-4.0", "home": "https://github.com/donnemartin/system-design-primer",
     "urls": [f"{PRIMER}/README.md"] + [f"{PRIMER}/solutions/system_design/{s}/README.md" for s in (
         "mint", "pastebin", "query_cache", "sales_rank", "scaling_aws", "social_graph", "twitter", "web_crawler")]},
]
MIN_CHARS = 1000  # ponytail: drops 404s, stubs and index pages by length; add a content check if junk slips through
CARD = """---
license: other
license_name: mixed-per-row
language:
- en
task_categories:
- text-generation
tags:
- system-design
- software-architecture
- halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
---
# System design corpus

Made for the White Circle Halo Competition. Openly licensed system-design and architecture write-ups,
scraped with Firecrawl on {date}. One row per page, with its source URL and license.

| Source | License | Rows |
|---|---|---|
{table}

Columns: `id`, `source`, `url`, `title`, `license`, `text`, `scraped_at`. Each row keeps the license of its
source, and reuse must follow it: attribution for every row, and share-alike for CC-BY-SA-4.0 rows.
"""


def firecrawl(*args, tries=4):
    """Runs the Firecrawl CLI, retrying with backoff; raises with Firecrawl's own error text."""
    for attempt in range(tries):
        p = subprocess.run(["firecrawl", *args], capture_output=True, text=True, timeout=300)
        if p.returncode == 0:
            return
        err = (p.stderr or p.stdout).strip()[-300:]
        time.sleep(10 * 2 ** attempt)  # ponytail: blind backoff; parse Retry-After if limits stay tight
    raise RuntimeError(err)


def discover(src):
    if "urls" in src:
        return src["urls"]
    out = ROOT / "maps" / f"{src['name']}.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        firecrawl("map", src["map"], "--limit", "1000", "--json", "-o", str(out),
                  *(["--search", src["search"]] if "search" in src else []))
    links = json.loads(out.read_text())["data"]["links"]
    return sorted({x["url"].rstrip("/") for x in links if re.search(src["keep"], x["url"])})


def scrape(url):
    out = ROOT / "raw" / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    try:
        if not out.exists():
            firecrawl("scrape", url, "--only-main-content", "--format", "markdown", "--json", "-o", str(out))
        return json.loads(out.read_text())
    except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as e:
        out.unlink(missing_ok=True)
        print(f"skip {url}: {e}", flush=True)
        return None


def to_row(src, url, page):
    meta, text = page.get("metadata") or {}, (page.get("markdown") or "").strip()
    if meta.get("statusCode") != 200 or len(text) < MIN_CHARS:
        return None
    return {"id": hashlib.sha1(text.encode()).hexdigest()[:16], "source": src["name"], "url": url,
            "title": meta.get("title") or "", "license": src["license"], "text": text,
            "scraped_at": datetime.date.today().isoformat()}


def build(limit):
    (ROOT / "raw").mkdir(parents=True, exist_ok=True)
    rows, seen, table = [], set(), []
    for src in SOURCES:
        urls = discover(src)[:limit]
        with ThreadPoolExecutor(2) as pool:  # ponytail: 2 = this Firecrawl plan's concurrency limit
            pages = list(pool.map(scrape, urls))
        kept = 0
        for url, page in zip(urls, pages):
            row = page and to_row(src, url, page)
            if row and row["id"] not in seen:
                seen.add(row["id"])
                rows.append(row)
                kept += 1
        table.append(f"| [{src['name']}]({src['home']}) | {src['license']} | {kept} |")
        print(f"{src['name']}: {len(urls)} urls, {kept} kept", flush=True)
    out = ROOT / "out"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "README.md").write_text(CARD.format(date=datetime.date.today().isoformat(), table="\n".join(table)))
    print(f"total: {len(rows)} rows, {sum(len(r['text']) for r in rows):,} chars -> {out}")


def push(repo):
    subprocess.run(["hf", "repos", "create", repo, "--repo-type", "dataset", "--private", "--exist-ok"], check=True)
    subprocess.run(["hf", "upload", repo, str(ROOT / "out"), ".", "--repo-type", "dataset",
                    "--commit-message", "System design corpus scraped with Firecrawl"], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, help="max URLs per source, for smoke runs")
    p.add_argument("--push", metavar="REPO", help="HF dataset repo to create (private) and upload to")
    a = p.parse_args()
    build(a.limit)
    if a.push:
        push(a.push)
