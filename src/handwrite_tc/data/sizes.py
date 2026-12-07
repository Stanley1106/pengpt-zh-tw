"""Natural size of each character, measured on real handwriting, for layout.

A character's size is max(ink height, ink width), so flat characters such as 一 have a stable measure. Each writer's
data is already scaled to a common median height (stust convert), so per-character medians across writers give
how large a character is relative to others: 一 and 口 small, 門 and 龍 large. Also records how much one writer's
sizes vary around those medians (log scale), which layout uses as its size jitter.

usage: handwrite-tc sizes DATASET.hand.parquet OUT.json [--min-samples 5]
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def measure(dataset, pengpt, min_samples=5):
    from ..vendor import pengpt_modules
    strokes = pengpt_modules(pengpt, "strokes")
    chars, writers, size, height = [], [], [], []
    for r in strokes.read_strokes(dataset):
        if len(r["label"]) != 1 or not r["strokes"]:
            continue
        p = np.concatenate(r["strokes"])
        h, w = np.ptp(p[:, 1]), np.ptp(p[:, 0])
        chars.append(r["label"]); writers.append(r["writer"] or "?")
        size.append(max(h, w)); height.append(h)
    size = np.array(size)
    by = collections.defaultdict(list)
    for c, s in zip(chars, size):
        by[c].append(s)
    table = {c: round(float(np.median(v)), 4) for c, v in sorted(by.items()) if len(v) >= min_samples}

    # within-writer spread: log size minus the character's median and the writer's own mean offset
    known = np.array([c in table for c in chars])
    res = np.log(size[known]) - np.log([table[c] for c, k in zip(chars, known) if k])
    w = np.array(writers)[known]
    offset = {x: res[w == x].mean() for x in set(w)}
    res -= np.array([offset[x] for x in w])
    return {"meta": {"source": str(dataset), "samples": int(known.sum()), "characters": len(table),
                     "median_size": round(float(np.median(list(table.values()))), 4),
                     "median_height": round(float(np.median(height)), 4),
                     "log_size_sd_within_writer": round(float(res.std()), 4)},
            "chars": table}


def main(argv=None):
    from ..config import Config
    ap = argparse.ArgumentParser(prog="handwrite-tc sizes", description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset"); ap.add_argument("out")
    ap.add_argument("--min-samples", type=int, default=5)
    a = ap.parse_args(argv)
    out = measure(a.dataset, Config.from_env().pengpt, a.min_samples)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{a.out}: {json.dumps(out['meta'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()
