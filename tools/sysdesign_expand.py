#!/usr/bin/env python3
"""Build a reviewed raw design corpus from a URL manifest and saved Firecrawl batches."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

RULES = {
    'go-blog': ('go.dev', 'CC-BY-4.0', 'https://go.dev/copyright'),
    'kubernetes-blog': ('kubernetes.io', 'CC-BY-4.0', 'https://github.com/kubernetes/website/blob/main/LICENSE'),
    'martin-kleppmann': ('martin.kleppmann.com', 'CC-BY-3.0', 'https://martin.kleppmann.com/archive.html'),
    'wikitech-postmortems': ('wikitech.wikimedia.org', 'CC-BY-SA-4.0', 'https://wikitech.wikimedia.org/wiki/Wikitech:Copyrights'),
}
STOP = {
    'go-blog': r'^\*\*(?:Next article|Previous article|\[Blog Index)|^go\.dev uses cookies',
    'kubernetes-blog': r'^- \[(?:←Previous|Next→)|^Last modified ',
    'martin-kleppmann': r'^If you found this post useful|^To get notified|^Disqus Comments|https?://(?:[^/]+\.)?disqus\.com/',
    'wikitech-postmortems': r'^Retrieved from |^\[Categor(?:y|ies)\]',
}
REVIEW = re.compile(
    r'all rights reserved|reproduced (?:with|by) permission|not (?:covered by|licensed under) (?:the |this |a )?(?:licen[cs]e|creative commons|CC-BY)|'
    r'(?i:(?:private key|client.secret|password|access.token|api.key)\s{0,8}[:=]\s{0,8}["\']?[A-Za-z0-9_+/=-]{12,})|'
    r'-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|\b(?:ghp_|gho_|github_pat_|sk_live_|xox[baprs]-|AKIA)[A-Za-z0-9_-]{12,}|'
    r'\b(?:CVE-\d{4}-\d{4,}|remote code execution|exploit payload|proof.of.concept exploit)\b', re.I
)
EMAIL = re.compile(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b')
IPV4 = re.compile(r'(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])')


def key(url):
    p = urlsplit(url or '')
    return p.netloc.lower() + unquote(p.path).rstrip('/')


def clean(source, text):
    title = re.search(r'^# (?!\[The Go Blog\])(.+)$', text, re.M)
    if title:
        text = text[title.start():]
    boundary = re.search(STOP[source], text, re.M)
    if boundary:
        text = text[:boundary.start()]
    text = re.sub(r'^( {0,3})(`{3,}|~{3,})[^\n]*\n.*?^\1\2[ \t]*$', '', text, flags=re.M | re.S)
    text = '\n'.join(line for line in text.splitlines() if not (
        '![' in line or line.startswith(('    ', '\t', '[Jump to content]', '[Skip to content]', 'From Wikitech'))
        or (source == 'wikitech-postmortems' and re.search(r'slack\.com|[\w.-]+\.wmnet\b|\| (?:People paged|Coordinators) \|', line, re.I))
    ))
    text = EMAIL.sub('[email omitted]', text)
    if source == 'wikitech-postmortems':
        text = IPV4.sub('[numeric address omitted]', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def from_page(url, source, topic, page, date):
    meta = page.get('metadata', {})
    host, license_id, evidence = RULES[source]
    canonical = meta.get('url') or meta.get('og:url') or url
    if meta.get('statusCode') != 200 or urlsplit(url).netloc != host or key(canonical) != key(url):
        raise ValueError('HTTP error, host mismatch or redirect')
    raw = page.get('markdown') or ''
    text = clean(source, raw)
    if len(text) < 1000 or len(re.findall(r'[A-Za-z]{3,}', text)) < 125:
        raise ValueError('not enough article prose')
    if re.search(r'^(?: {0,3})(?:`{3,}|~{3,})', text, re.M):
        raise ValueError('unmatched code fence')
    if REVIEW.search(text):
        raise ValueError('license, sensitive or security-content review flag')
    title = meta.get('title') or meta.get('og:title')
    if not title:
        raise ValueError('no article title')
    author = meta.get('author')
    history = None
    if source == 'go-blog':
        m = re.search(r'^# [^\n]+\n\n([^\n]+)\n\n\d{1,2} [A-Za-z]+ \d{4}', text, re.M)
        author = author or (m.group(1).strip() if m else None)
    elif source == 'kubernetes-blog':
        m = re.search(r'^By ([\s\S]{1,500}?)\s*(?:\\\|\s*|\n)(?:\n|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|$)', text, re.M)
        author = author or (m.group(1).strip() if m else 'Kubernetes website contributors')
    elif source == 'martin-kleppmann':
        if not re.search(r'^Published by Martin Kleppmann\b', text, re.M):
            raise ValueError('author not verified')
        author = author or 'Martin Kleppmann'
    else:
        if re.search(r'^\*\*document status\*\*:\s*(?:draft|stub)\b', text, re.I | re.M):
            raise ValueError('incident report marked draft or stub')
        author = 'Wikitech contributors'
        m = re.search(r'\]\((https://wikitech\.wikimedia\.org/w/index\.php\?title=[^\s)]+&oldid=\d+)\)', raw)
        if not m:
            raise ValueError('no revision URL')
        history = m.group(1)
    if source == 'go-blog' and not author:
        raise ValueError('no Go Blog byline found')
    return dict(id=hashlib.sha256(url.encode()).hexdigest()[:20], source=source, url=url,
                title=title, text=text, license=license_id, scraped_at=date,
                author=author, license_url=evidence, revision_url=history, topic=topic)


def fingerprint(text):
    return hashlib.sha256(' '.join(re.findall(r'\w+', text.casefold())).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--date', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--review-exclusions', type=Path)
    p.add_argument('batches', type=Path, nargs='+')
    args = p.parse_args()
    base = [json.loads(line) for line in args.base.read_text().splitlines()]
    seen_urls = {key(row['url']) for row in base}
    seen_text = {fingerprint(row['text']) for row in base}
    pages = {key(page.get('metadata', {}).get('sourceURL')): page for batch in args.batches
             for page in json.loads(batch.read_text()).get('data', [])}
    excluded = set(args.review_exclusions.read_text().splitlines()) if args.review_exclusions else set()
    kept, skipped = [], []
    with args.manifest.open(newline='') as f:
        for entry in csv.DictReader(f, delimiter='\t'):
            url, source, topic = (entry[k] for k in ('url', 'source', 'topic'))
            try:
                if url in excluded:
                    raise ValueError('manually excluded after content review')
                if key(url) not in pages:
                    raise ValueError('no Firecrawl result')
                row = from_page(url, source, topic, pages[key(url)], args.date)
                text_hash = fingerprint(row['text'])
                if key(url) in seen_urls or text_hash in seen_text:
                    raise ValueError('duplicate URL or normalized text')
                seen_urls.add(key(url))
                seen_text.add(text_hash)
                kept.append(row)
            except ValueError as e:
                skipped.append(dict(url=url, source=source, reason=str(e)))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('additions.jsonl', kept), ('skips.jsonl', skipped)]:
        (args.out / name).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    print(json.dumps(dict(base_rows=len(base), additions=Counter(r['source'] for r in kept),
                          topics=Counter(r['topic'] for r in kept), skipped=Counter(r['reason'] for r in skipped)), indent=2))


if __name__ == '__main__':
    main()
