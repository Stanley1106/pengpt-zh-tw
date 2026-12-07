"""Compare stroke order: Taiwan MOE (g0v zh-stroke-data) vs Make Me a Hanzi, over characters in both.
Strokes are matched by shape (Hungarian on start/end points after bbox normalisation); a character
'differs in order' when the match is not the identity."""
import json, os, sys, numpy as np
from scipy.optimize import linear_sum_assignment
g0v_dir, graphics = sys.argv[1], sys.argv[2]
mm = {}
for l in open(graphics, encoding='utf-8'):
    d = json.loads(l); mm[d['character']] = [np.array(s, float) * [1, -1] for s in d['medians']]
def norm(strokes):
    p = np.concatenate(strokes); lo, hi = p.min(0), p.max(0); s = (hi - lo).max() or 1
    return [(st - lo) / s for st in strokes]
def feat(st):
    return np.r_[st[0], st[-1], st.mean(0)]
same_n = diff_n = same_order = diff_order = 0; examples = []
for f in sorted(os.listdir(g0v_dir)):
    c = chr(int(f[:-5], 16))
    if c not in mm: continue
    moe = [np.array([[t['x'], t['y']] for t in s['track']], float) for s in json.load(open(os.path.join(g0v_dir, f)))]
    if len(moe) != len(mm[c]): diff_n += 1; continue
    same_n += 1
    a, b = norm(moe), norm(mm[c])
    cost = np.array([[np.linalg.norm(feat(x) - feat(y)) for y in b] for x in a])
    r, col = linear_sum_assignment(cost)
    if (col == np.arange(len(col))).all(): same_order += 1
    else:
        diff_order += 1
        if len(examples) < 40: examples.append(c)
total = same_n + diff_n
print(f"characters in both: {total}")
print(f"  different stroke count: {diff_n} ({diff_n/total:.1%})")
print(f"  same count, same order: {same_order} ({same_order/total:.1%})")
print(f"  same count, different order: {diff_order} ({diff_order/total:.1%})")
print("examples:", "".join(examples))
