"""Fetch Taiwan MOE stroke data: the skeletons that tell the model which character to write, in Taiwan stroke order.

The MOE stroke-order site (國字標準字體筆順學習網) has 6,063 characters. Each character's animation page embeds its
stroke XML: per stroke an outline and a centre-line track, in a 2048-unit frame with y down. The files are saved
verbatim. (g0v zh-stroke-data scraped the same XML for 4,808 characters around 2013, but MOE has redrawn many glyphs
since: in a sample, 19 of 24 differ, so the live site is the source.)

Licence: the stroke animations are CC BY-NC-ND 3.0 TW (Ministry of Education). Keep the files out of the repository
(they go under data/), use them non-commercially, and credit the source.

usage: handwrite-tc moe OUT_DIR [--delay 0.5] [--limit N]
  Writes OUT_DIR/<hex codepoint>.xml. Characters already there are skipped, so an interrupted run can be re-run.
"""
import argparse
import csv
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

SITE = "https://stroke-order.learningweb.moe.edu.tw"
LIST = SITE + "/file/files/%E5%85%A8%E7%AD%86%E9%A0%86%E5%8B%95%E7%95%AB%E5%B5%8C%E5%85%A5%E7%A2%BC%E7%B6%B2%E5%9D%80%E5%88%97%E8%A1%A8.csv"
PAGE = SITE + "/dictFrame.jsp?ID={}"
HEADERS = {"User-Agent": "Mozilla/5.0 (handwrite-tc; non-commercial research)"}


def get(url, timeout=30):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
        return r.read().decode("utf-8-sig")


def characters():
    """the site's own list of every character it has a stroke animation for"""
    rows = csv.reader(io.StringIO(get(LIST)))
    return [row[2] for row in rows if row and row[0].strip().isdigit()]


def stroke_xml(c):
    """the stroke XML embedded in the character's animation page (var xml={ID:"..."})"""
    page = get(PAGE.format(ord(c)))
    m = re.search(r"var xml=\{\s*%d\s*:\s*(\"(?:[^\"\\]|\\.)*\")" % ord(c), page)
    if not m:
        raise ValueError("no stroke XML in page")
    xml = json.loads(m.group(1))
    if "<Stroke>" not in xml:
        raise ValueError("XML has no strokes")
    return xml


def fetch(out, delay=0.5, limit=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    have = {int(p.stem, 16) for p in out.glob("*.xml")}
    todo = [c for c in characters() if ord(c) not in have]
    if limit:
        todo = todo[:limit]
    print(f"{len(todo):,} characters to fetch into {out}", flush=True)
    failed = []
    for i, c in enumerate(todo, 1):
        try:
            (out / f"{ord(c):x}.xml").write_text(stroke_xml(c), encoding="utf-8")
        except Exception as e:                       # keep going; report at the end, a re-run retries them
            failed.append(c)
            print(f"  {c} U+{ord(c):04X}: {e}", flush=True)
        if i % 100 == 0:
            print(f"  {i:,}/{len(todo):,}", flush=True)
        time.sleep(delay)
    print(f"done: {len(todo) - len(failed):,} fetched, {len(failed)} failed {''.join(failed)}")
    return failed


def main(argv=None):
    ap = argparse.ArgumentParser(prog="handwrite-tc moe", description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between requests (be polite)")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    return 1 if fetch(a.out, a.delay, a.limit) else 0


if __name__ == "__main__":
    sys.exit(main())
