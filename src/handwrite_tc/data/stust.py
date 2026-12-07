"""STUST EECS Chinese MNIST (Tegaki character-collection XML) -> a PenGPT .hand.parquet, plus a data report.

Tegaki format: <character-collection><set name="字"><character><utf8>字</utf8><strokes><stroke>
<point x=".." y=".." timestamp=".."/>...  There is no writer field. Each character has three <set> blocks; the writer
of a sample is its (block, position), which `writers` verified on the full file: style features differ across keys
with F 440-3,180 against ~1 for keys shuffled within character, and key means replicate across halves of the
characters (r 0.97-0.999). The head slots of blocks 1 and 2 are the exception (see writer_name).

Frame, as in PenGPT-Chinese's prep_casia.py: y down, every writer scaled so that their median character is --height
tall, each character's ink box centred on y = -height/2 with its left edge at x = 0, points about 0.01 apart.

usage:
  handwrite-tc stust report word-zh_TW-final.xml[.xz]                    # format and quality report only
  handwrite-tc stust writers word-zh_TW-final.xml[.xz] [FEATS.npz]       # is (block, position) a writer?
  handwrite-tc stust convert word-zh_TW-final.xml[.xz] OUT.hand.parquet  # PenGPT-Chinese from HANDWRITE_PENGPT
          [--height 0.22] [--min-chars 100] [--test-writers 6]
The convert step also writes OUT.test-writers.txt (held-out writers, chosen by seed) for evaluation.
"""
import argparse, collections, hashlib, json, lzma, os
import xml.etree.ElementTree as ET
import numpy as np

SPACING = 0.01


def open_any(path):
    return lzma.open(path, "rb") if path.endswith(".xz") else open(path, "rb")


def samples(path, dedupe=True):
    """yield (char, (block, position), strokes[list of (n,3) arrays: x, y, t or nan]).

    A character can appear in several <set> blocks; block counts those blocks per character and position counts
    samples inside a block. Exact duplicate samples (same points) are dropped when dedupe is on, and samples whose
    <utf8> label differs from their set's name are always dropped (positions still count them)."""
    char, index, strokes, stroke = None, 0, None, None
    blocks, seen = collections.Counter(), set()
    for event, el in ET.iterparse(open_any(path), events=("start", "end")):
        tag = el.tag
        if event == "start":
            if tag == "set":
                char, index = el.get("name"), 0
                block = blocks[char]; blocks[char] += 1
            elif tag == "strokes":
                strokes = []
            elif tag == "stroke":
                stroke = []
            elif tag == "point":
                t = el.get("timestamp")
                stroke.append((float(el.get("x")), float(el.get("y")), float(t) if t is not None else np.nan))
        else:
            if tag == "stroke":
                if stroke:
                    strokes.append(np.array(stroke))
                stroke = None
            elif tag == "character":
                label = el.findtext("utf8") or char
                if strokes and label == char:      # 351 samples carry another label than their set (typos like
                                                   # "p", "z", or a neighbouring character): no telling which is right
                    key = hashlib.md5(label.encode() + np.concatenate(strokes)[:, :2].astype(np.int32).tobytes()).digest()
                    if not (dedupe and key in seen):
                        seen.add(key)
                        yield label, (block, index), strokes
                index += 1
                el.clear()
            elif tag == "set":
                el.clear()


def resample(s, step):
    s = s[np.r_[True, (np.diff(s, axis=0) != 0).any(1)]]
    if len(s) < 2:
        return s
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]
    t = np.linspace(0, L[-1], max(2, int(round(L[-1] / step)) + 1))
    return np.c_[np.interp(t, L, s[:, 0]), np.interp(t, L, s[:, 1])]


def report(path):
    total = sum(1 for _ in samples(path, dedupe=False))
    n, chars, writers = 0, collections.Counter(), collections.Counter()
    shape = collections.defaultdict(collections.Counter)          # char -> block -> unique samples
    n_strokes, n_points, has_t, monotone, dur = [], [], 0, 0, []
    for c, w, st in samples(path):
        n += 1; chars[c] += 1; writers[w] += 1; shape[c][w[0]] += 1
        n_strokes.append(len(st)); n_points.append(sum(len(s) for s in st))
        t = np.concatenate([s[:, 2] for s in st])
        if np.isfinite(t).all():
            has_t += 1
            monotone += bool((np.diff(t) >= 0).all())
            dur.append(t[-1] - t[0])
    q = lambda a: np.percentile(a, [5, 50, 95]).round(1).tolist() if len(a) else None
    patterns = collections.Counter(tuple(v[b] for b in sorted(v)) for v in shape.values())
    out = {"raw samples": total, "duplicates dropped": total - n, "samples": n,
           "blocks per char": dict(collections.Counter(len(v) for v in shape.values()).most_common(8)),
           "most common block-size patterns (unique samples per block)": [[list(k), v] for k, v in patterns.most_common(8)], "characters": len(chars), "distinct (block, position) keys": len(writers),
           "samples per char [min, median, max]": [min(chars.values()), int(np.median(list(chars.values()))), max(chars.values())],
           "samples per writer [min, median, max]": [min(writers.values()), int(np.median(list(writers.values()))), max(writers.values())],
           "strokes per char p5/50/95": q(n_strokes), "points per char p5/50/95": q(n_points),
           "with timestamps": f"{has_t} ({has_t / max(n, 1):.1%})",
           "timestamps non-decreasing": f"{monotone} of {has_t}",
           "writing time ms p5/50/95": q(dur)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


FEATURES = ("log writing time", "log height", "log aspect w/h", "log pen speed", "pen-up fraction", "strokes")


def features(st):
    """style features of one sample: timing, size, shape and fluency, all independent of the canvas offset."""
    p = np.concatenate(st)
    w, h = np.ptp(p[:, 0]) + 1, np.ptp(p[:, 1]) + 1
    dur = p[-1, 2] - p[0, 2] + 1
    down = sum(s[-1, 2] - s[0, 2] for s in st) + 1
    path = sum(np.hypot(*np.diff(s[:, :2], axis=0).T).sum() for s in st)
    return [np.log(dur), np.log(h), np.log(w / h), np.log(path / down + 1e-3), 1 - down / dur, len(st)]


def writers(path, out, seed=0):
    """Is (block, position) a writer? Coverage and duplicate sources per key, then per-feature tests on the
    residuals after removing each character's mean: one-way F across keys, and split-half reliability (do key means
    over one half of the characters predict key means over the other half), each against keys shuffled within
    character."""
    seen, dup_src = {}, collections.Counter()
    keys, chars, feats = [], [], []
    for c, w, st in samples(path, dedupe=False):
        h = hashlib.md5(c.encode() + np.concatenate(st)[:, :2].astype(np.int32).tobytes()).digest()
        if h in seen:
            dup_src[(seen[h], w)] += 1
            continue
        seen[h] = w
        keys.append(w); chars.append(c); feats.append(features(st))
    key_ids = {k: i for i, k in enumerate(sorted(set(keys)))}
    k = np.array([key_ids[x] for x in keys]); f = np.array(feats)
    _, ci = np.unique(chars, return_inverse=True)
    char_sum = np.zeros((ci.max() + 1, f.shape[1])); np.add.at(char_sum, ci, f)
    r = f - char_sum[ci] / np.bincount(ci)[ci, None]

    def stats(kk):
        nk = np.bincount(kk, minlength=len(key_ids)); ok = nk[kk] >= 50
        kk, rr = kk[ok], r[ok]; nk = np.bincount(kk); used = nk > 0
        mean = np.zeros((len(nk), r.shape[1])); np.add.at(mean, kk, rr); mean[used] /= nk[used, None]
        ssb = (nk[:, None] * mean ** 2).sum(0); ssw = ((rr - mean[kk]) ** 2).sum(0)
        g = used.sum(); F = (ssb / (g - 1)) / (ssw / (len(rr) - g))
        half = (ci[ok] % 2).astype(bool); m = []
        for part in (half, ~half):
            s = np.zeros((len(nk), r.shape[1])); n = np.bincount(kk[part], minlength=len(nk))
            np.add.at(s, kk[part], rr[part]); m.append(s[used] / np.maximum(n[used], 1)[:, None])
        rel = [np.corrcoef(m[0][:, j], m[1][:, j])[0, 1] for j in range(r.shape[1])]
        return F, rel, int(g)

    rng = np.random.default_rng(seed)
    shuffled = k.copy()
    for idx in np.split(np.argsort(ci, kind="stable"), np.cumsum(np.bincount(ci))[:-1]):
        shuffled[idx] = rng.permutation(k[idx])
    F, rel, g = stats(k); Fs, rels, _ = stats(shuffled)
    cover = collections.Counter(keys)
    res = {"unique samples": len(keys), "keys": len(key_ids), "keys with >= 50 samples (tested)": g,
           "samples per key (block, position): count": {f"b{b}p{p:02d}": cover[(b, p)] for b, p in sorted(cover)},
           "duplicate sources, top (original key -> duplicate key: count)":
               [[f"b{a[0]}p{a[1]:02d} -> b{b[0]}p{b[1]:02d}", n] for (a, b), n in dup_src.most_common(20)],
           "F across keys (shuffled)": {n: [round(float(a), 1), round(float(b), 2)] for n, a, b in zip(FEATURES, F, Fs)},
           "split-half reliability of key means (shuffled)":
               {n: [round(float(a), 3), round(float(b), 3)] for n, a, b in zip(FEATURES, rel, rels)}}
    text = json.dumps(res, ensure_ascii=False, indent=1)
    print(text)
    if out:
        np.savez_compressed(out, key=np.array([f"b{b}p{p:02d}" for b, p in keys]), char=np.array(chars), feat=f,
                            names=np.array(FEATURES))
    return res


def writer_name(block, position):
    """Blocks 1 and 2 open with copies of block 0's first three samples; where block 0 lacks one, that slot holds a
    new sample from varying writers (its style matches neither block 0's slot nor any single key), so those samples
    are kept without a writer."""
    return "" if block > 0 and position < 3 else f"stust-b{block}p{position:02d}"


def convert(path, out, pengpt, height, min_chars, test_writers, seed=0):
    from ..vendor import pengpt_modules
    save_strokes = pengpt_modules(pengpt, "strokes").save_strokes
    by_writer = collections.defaultdict(list)
    for c, w, st in samples(path):
        if len(c) == 1 and "一" <= c <= "鿿":
            by_writer[writer_name(*w)].append((c, w, [s[:, :2] for s in st]))
    records = []
    for name, items in sorted(by_writer.items()):
        if name and len(items) < min_chars:
            continue
        k = height / np.median([np.ptp(np.concatenate(st)[:, 1]) for _, _, st in items])
        for c, w, st in items:
            p = np.concatenate(st); lo, hi = p.min(0), p.max(0)
            if (hi - lo).max() * k > 4 * height:
                continue
            origin = np.array([lo[0], (lo[1] + hi[1]) / 2 + height / (2 * k)])
            records.append({"id": f"stust-{c}-{w[0]}-{w[1]}", "label": c, "writer": name,
                            "strokes": [resample((s - origin) * k, SPACING) for s in st]})
    save_strokes(records, out, unit=1e-3)
    ws = sorted({r["writer"] for r in records if r["writer"]})
    held = sorted(np.random.default_rng(seed).choice(ws, min(test_writers, len(ws)), replace=False))
    open(os.path.splitext(out)[0] + ".test-writers.txt", "w").write("\n".join(held) + "\n")
    print(f"{out}: {len(records):,} samples, {len({r['label'] for r in records}):,} characters, {len(ws)} writers; "
          f"held-out writers: {' '.join(held)}")


def main(argv=None):
    from ..config import Config
    ap = argparse.ArgumentParser(prog="handwrite-tc stust", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["report", "writers", "convert"]); ap.add_argument("xml"); ap.add_argument("out", nargs="?")
    ap.add_argument("--height", type=float, default=0.22); ap.add_argument("--min-chars", type=int, default=100)
    ap.add_argument("--test-writers", type=int, default=6)
    a = ap.parse_args(argv)
    if a.cmd == "report":
        report(a.xml)
    elif a.cmd == "writers":
        writers(a.xml, a.out)
    else:
        if not a.out:
            ap.error("convert needs OUT.hand.parquet")
        convert(a.xml, a.out, Config.from_env().pengpt, a.height, a.min_chars, a.test_writers)


if __name__ == "__main__":
    main()
