"""Does conditioning on Taiwan MOE skeletons make PenGPT-Chinese write in Taiwan stroke order?

For characters whose MOE and Make Me a Hanzi (MMAH) orders differ, write each character twice (greedy, no writer):
once told by the MMAH skeleton, once by the MOE skeleton. Match the written strokes to each reference's strokes
(Hungarian on start/end/mean points, bbox-normalised) and count which order the writing follows.
usage: order_control.py ROOT G0V_JSON_DIR GRAPHICS OUT_DIR [N]
"""
import json, os, sys, shutil, subprocess
import numpy as np
from scipy.optimize import linear_sum_assignment

root, g0v, graphics, out = (os.path.abspath(p) for p in sys.argv[1:5])
N = int(sys.argv[5]) if len(sys.argv) > 5 else 60
os.makedirs(out, exist_ok=True)


def norm(strokes):
    p = np.concatenate(strokes); lo, hi = p.min(0), p.max(0); s = (hi - lo).max() or 1
    return [(st - lo) / s for st in strokes]


def feat(st):
    return np.r_[st[0], st[-1], st.mean(0)]


def order_of(written, ref):
    """permutation mapping written strokes to reference strokes, or None if counts differ"""
    if len(written) != len(ref):
        return None
    a, b = norm(written), norm(ref)
    cost = np.array([[np.linalg.norm(feat(x) - feat(y)) for y in b] for x in a])
    _, col = linear_sum_assignment(cost)
    return col


def load_refs():
    mm = {}
    for l in open(graphics, encoding="utf-8"):
        d = json.loads(l); mm[d["character"]] = [np.array(s, float) * [1, -1] for s in d["medians"]]
    moe = {}
    for f in os.listdir(g0v):
        c = chr(int(f[:-5], 16))
        if c in mm:
            moe[c] = [np.array([[t["x"], t["y"]] for t in s["track"]], float) for s in json.load(open(os.path.join(g0v, f)))]
    return mm, moe


if __name__ == "__main__" and os.environ.get("ORDER_CHILD") is None:
    mm, moe = load_refs()
    diff = []
    for c in sorted(moe):
        if len(moe[c]) == len(mm[c]):
            p = order_of(moe[c], mm[c])
            if p is not None and not (p == np.arange(len(p))).all():
                diff.append(c)
    rng = np.random.default_rng(0)
    chars = "".join(rng.choice(diff, min(N, len(diff)), replace=False))
    open(f"{out}/chars.txt", "w", encoding="utf-8").write(chars)
    print(f"{len(diff)} characters differ in order; testing {len(chars)}: {chars}")

    # build an MOE-told glyph table: same frame and scale as the MMAH table, MOE strokes for the test characters
    sys.path.insert(1, f"{root}/pengpt"); sys.path.insert(1, f"{root}/scripts")
    from strokes import read_strokes, save_strokes
    from prep_glyphs import resample, SPACING
    table = f"{root}/data/glyph_kai.hand.parquet"
    recs = read_strokes(table)
    by = {r["label"]: r for r in recs}
    h = lambda st: np.ptp(np.concatenate(st)[:, 1])
    for c in chars:
        ref = by[c]["strokes"]; height = h(ref)
        st = moe[c]; p = np.concatenate(st); lo, hi = p.min(0), p.max(0)
        k = height / (hi[1] - lo[1])
        origin = np.array([lo[0], (lo[1] + hi[1]) / 2 + height / (2 * k)])
        by[c]["strokes"] = [resample((s - origin) * k, SPACING) for s in st if len(s) > 1]
    moe_table = f"{out}/glyph_moe.hand.parquet"
    save_strokes(list(by.values()), moe_table, unit=1e-3)

    results = {}
    backup = f"{out}/glyph_kai.backup.parquet"
    shutil.copy(table, backup)
    try:
        for told, path in (("mmah", backup), ("moe", moe_table)):
            shutil.copy(path, table)
            env = dict(os.environ, ORDER_CHILD=told)
            subprocess.run([sys.executable, __file__, *sys.argv[1:5]], env=env, check=True)
    finally:
        shutil.copy(backup, table)

    rows = []
    for told in ("mmah", "moe"):
        w = json.load(open(f"{out}/written_{told}.json", encoding="utf-8"))
        n = moe_hits = mm_hits = 0
        for c in chars:
            st = [np.array(s) for s in w.get(c, [])]
            if not st:
                continue
            pm, pt = order_of(st, mm[c]), order_of(st, moe[c])
            if pm is None:
                continue
            n += 1
            mm_hits += (pm == np.arange(len(pm))).all()
            moe_hits += (pt == np.arange(len(pt))).all()
        rows.append((told, n, mm_hits, moe_hits))
    print(f"\n{'told by':8s} {'scored':>6s} {'follows MMAH':>13s} {'follows MOE':>12s}")
    for told, n, a, b in rows:
        print(f"{told:8s} {n:6d} {a:6d} ({a/max(n,1):5.1%}) {b:5d} ({b/max(n,1):5.1%})")
    print("(scored = characters written with the same number of strokes as the references)")

elif __name__ == "__main__":
    told = os.environ["ORDER_CHILD"]
    sys.path.insert(1, f"{root}/pengpt"); os.chdir(f"{root}/pengpt")
    import torch
    import pengpt as P
    torch.set_num_threads(4)
    model, ds, cfg, _ = P.load_for_sampling(f"{root}/weights/pengpt-chinese-5.2M.pt", "cpu")
    chars = open(f"{out}/chars.txt", encoding="utf-8").read()
    params = P.SampleParams(do_sample=False, max_tokens=cfg.max_seq_length - 1, source="")
    written = {}
    for c in chars:
        words, _ = P.write(model, ds, c, params)
        if words:
            written[c] = [s.tolist() for s in P.to_strokes(words[0])]
    json.dump(written, open(f"{out}/written_{told}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(told, "wrote", len(written))
