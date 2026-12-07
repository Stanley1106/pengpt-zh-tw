"""Glyph table that tells PenGPT-Chinese characters by Taiwan MOE skeletons (handwrite-tc moe), falling back to
Make Me a Hanzi (MMAH) where MOE has none, in the frame and scale of the released glyph_kai table.

Covers every MOE character, the released table's characters and every character of the given datasets that has
either skeleton, and writes the dataset characters with no skeleton to EXCLUDE: a skeleton-told model learns
nothing from them. Datasets are needed only for training.

usage: handwrite-tc glyphs MOE_XML_DIR GRAPHICS OUT.hand.parquet EXCLUDE.txt [DATASET.hand.parquet ...]
  PenGPT-Chinese (pengpt/, scripts/, data/glyph_kai.hand.parquet, weights/) comes from HANDWRITE_PENGPT.
"""
import argparse
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HEIGHT = 0.22


def is_hanzi(c):
    return len(c) == 1 and "一" <= c <= "鿿"


def moe_tracks(directory, want):
    """centre-line track of each stroke, from MOE stroke XML files named by hex codepoint"""
    out = {}
    for f in os.listdir(directory):
        stem, ext = os.path.splitext(f)
        if ext != ".xml" or not re.fullmatch(r"[0-9a-fA-F]+", stem) or chr(int(stem, 16)) not in want:
            continue
        tracks = [[(float(m.get("x")), float(m.get("y"))) for m in s.findall("Track/MoveTo")]
                  for s in ET.parse(os.path.join(directory, f)).getroot().iter("Stroke")]
        st = [np.array(t, float) for t in tracks if len(t) > 1]
        if st:
            out[chr(int(stem, 16))] = st
    return out


def build(pengpt, moe, graphics, out, exclude, datasets):
    from ..vendor import pengpt_modules
    prep_glyphs, strokes = pengpt_modules(pengpt, "prep_glyphs", "strokes")
    labels = lambda p: set(pq.read_table(p, columns=["label"])["label"].to_pylist())
    released = strokes.read_strokes(f"{pengpt}/data/glyph_kai.hand.parquet")
    kai = {r["label"] for r in released}
    data_chars = {c for p in datasets for c in labels(p) if is_hanzi(c)}
    moe_chars = {chr(int(f[:-4], 16)) for f in os.listdir(moe) if re.fullmatch(r"[0-9a-fA-F]+\.xml", f)}
    want = kai | data_chars | moe_chars

    # MMAH for everything it has, rescaled so a shared character matches the released table
    mmah = {r["label"]: r for r in prep_glyphs.skeletons(graphics, want, HEIGHT, sorted(kai))}
    h = lambda st: np.ptp(np.concatenate(st)[:, 1])
    fix = h({r["label"]: r for r in released}["明"]["strokes"]) / h(mmah["明"]["strokes"])
    for r in mmah.values():
        r["strokes"] = [s * fix for s in r["strokes"]]

    # MOE: y already points down; one scale for all, the median height ratio to MMAH over shared characters
    moe_raw = moe_tracks(moe, want)
    k = np.median([h(mmah[c]["strokes"]) / h(moe_raw[c]) for c in moe_raw if c in mmah])
    records = dict(mmah)
    for c, st in moe_raw.items():
        p = np.concatenate(st); lo, hi = p.min(0), p.max(0)
        origin = np.array([lo[0], (lo[1] + hi[1]) / 2 + HEIGHT / 2 / k])
        records[c] = {"id": f"moe/{c}", "label": c, "writer": "kai",
                      "strokes": [prep_glyphs.resample((s - origin) * k, prep_glyphs.SPACING) for s in st]}
    for c, r in records.items():
        r["skeleton"] = "moe" if c in moe_raw else "mmah"

    recs = [records[c] for c in sorted(records)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    strokes.save_strokes(recs, out, unit=1e-3)
    missing = sorted(data_chars - set(records))
    Path(exclude).write_text("\n".join(missing) + "\n", encoding="utf-8")

    n_moe = sum(r["skeleton"] == "moe" for r in recs)
    print(f"{out}: {len(recs):,} characters ({n_moe:,} MOE, {len(recs) - n_moe:,} MMAH); "
          f"MOE scale {k:.3g}, MMAH fix {fix:.3g}")
    print(f"dataset characters: {len(data_chars):,}, with a skeleton {len(data_chars & set(records)):,}, "
          f"without (-> {exclude}) {len(missing):,}")
    report_lengths(pengpt, recs)
    return recs


def report_lengths(pengpt, recs):
    """skeletons longer than the model's glyph_len are cut short when the model is told them"""
    import torch
    from ..vendor import pengpt_modules
    P, strokes = pengpt_modules(pengpt, "pengpt", "strokes")
    ckpt = torch.load(f"{pengpt}/weights/pengpt-chinese-5.2M.pt", map_location="cpu", weights_only=False)
    cfg = P.restore(ckpt["data_config"])
    tok = P.ScribeTokenizer(grid=cfg.grid, merges=ckpt["merges"])
    lens = np.array([len(tok.encode_word(strokes.to_points(r["strokes"]))) for r in recs])
    over = "".join(r["label"] for r, n in zip(recs, lens) if n > cfg.glyph_len)
    print(f"skeleton tokens p50/p95/max {np.percentile(lens, 50):.0f}/{np.percentile(lens, 95):.0f}/{lens.max()}; "
          f"over glyph_len {cfg.glyph_len}: {len(over)} ({over[:60]})")


def main(argv=None):
    from ..config import Config
    ap = argparse.ArgumentParser(prog="handwrite-tc glyphs", description=__doc__.split("\n\n")[0])
    ap.add_argument("moe"); ap.add_argument("graphics"); ap.add_argument("out"); ap.add_argument("exclude")
    ap.add_argument("datasets", nargs="*")
    a = ap.parse_args(argv)
    build(Config.from_env().pengpt, a.moe, a.graphics, a.out, a.exclude, a.datasets)


if __name__ == "__main__":
    main()
