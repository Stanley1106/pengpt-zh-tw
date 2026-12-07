"""Extend the released glyph table with extra (traditional) characters from Make Me a Hanzi, at the same scale."""
import sys, os, numpy as np, pyarrow.parquet as pq
root = sys.argv[1]
sys.path.insert(1, f"{root}/pengpt"); sys.path.insert(1, f"{root}/scripts")
from prep_glyphs import skeletons
from strokes import save_strokes, read_strokes as load_strokes
released, graphics, extra, out = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
old = load_strokes(released)
old_labels = {r["label"] for r in old}
want = old_labels | set(extra)
recs = skeletons(graphics, want, 0.22, sorted(old_labels))
# match scale to the released table using one shared character
ref = {r["label"]: r for r in old}["明"]; new = {r["label"]: r for r in recs}["明"]
h = lambda r: np.ptp(np.concatenate(r["strokes"])[:, 1])
s = h(ref) / h(new); print("scale fix:", s)
for r in recs:
    r["strokes"] = [st * s for st in r["strokes"]]
save_strokes(recs, out, unit=1e-3)
print(len(recs), "chars;", "extra added:", len(want - old_labels))
