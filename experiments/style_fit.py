"""Proxy test: can a new writer vector, fit from ~20 samples, make PenGPT-Chinese write in that hand?

Writer A (a training writer) plays "you": the model writes 20 characters in A's hand, a fresh vector is fit to them
with the model frozen, and the fitted vector then writes held-out traditional characters. Scores are the mean token
cross-entropy of A's own held-out writing under each vector (lower = closer to A's hand).
usage: style_fit.py ROOT CHECKPOINT OUT_DIR
"""
import os, sys, copy
import numpy as np, torch, torch.nn.functional as F

root, ckpt_path, out = sys.argv[1], os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3])
os.makedirs(out, exist_ok=True)
sys.path.insert(1, f"{root}/pengpt"); os.chdir(f"{root}/pengpt")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pengpt as P

torch.manual_seed(0); torch.set_num_threads(4)
model, ds, cfg, ck = P.load_for_sampling(ckpt_path, "cpu")
model.eval()
sources = list(ds.sources)
print("writers:", len(sources))

TRAIN_CHARS = list("的是不了人我在有他這中大來上國個到說們為子和你地出道也時年")[:20]
TEST_CHARS = list("臺灣學習體驗資訊網路電腦記憶問題讓")

def write_one(char, source, temp=0.7, seed=0):
    p = P.SampleParams(temperature=temp, do_sample=True, max_tokens=cfg.max_seq_length - 1, source=source, seed=seed)
    torch.manual_seed(seed)
    strokes, tokens = P.write(model, ds, char, p)
    return (strokes[0], tokens[0]) if tokens else (None, None)

def batch(chars, toks, src_id):
    items = [ds.make_item(t, ds.encode_text(c), src_id) for c, t in zip(chars, toks)]
    X, C, Y, S = (torch.stack(v) for v in zip(*items))
    n = int((X != ds.stroke_tok.PAD).sum(1).max()) + 1
    return X[:, :n], C, Y[:, :n], S

def ce(X, C, Y, S):
    with torch.no_grad():
        return model(X, C, Y, S)[1].item()

rng = np.random.default_rng(1)
cands = [s for s in sources if s]
A, B = cands[rng.integers(len(cands))], cands[rng.integers(len(cands))]
a_id, b_id = sources.index(A), sources.index(B)
print("writer A (plays you):", A, " control writer B:", B)

# 1. "your" handwriting samples, and A's held-out writing for scoring
train = [(c, *write_one(c, A, seed=i)) for i, c in enumerate(TRAIN_CHARS)]
train = [(c, s, t) for c, s, t in train if t is not None]
held = [(c, *write_one(c, A, seed=100 + i)) for i, c in enumerate(TEST_CHARS)]
held = [(c, s, t) for c, s, t in held if t is not None]

# 2. fit a fresh vector in a spare slot (B's), starting from the no-writer vector, model frozen
slot = b_id
orig_B = model.source_emb.weight[slot].detach().clone()
model.requires_grad_(False)
with torch.no_grad():
    model.source_emb.weight[slot] = model.source_emb.weight[0]
W = model.source_emb.weight
W.requires_grad_(True)
keep = torch.zeros(len(W), 1); keep[slot] = 1
opt = torch.optim.Adam([W], lr=0.3)
Xt, Ct, Yt, _ = batch([c for c, _, _ in train], [t for _, _, t in train], slot)
for step in range(61):
    loss = model(Xt, Ct, Yt, torch.full((len(Xt),), slot))[1]
    if step % 20 == 0: print(f"fit step {step}: loss {loss.item():.4f}")
    if step < 60:
        opt.zero_grad(); loss.backward(); W.grad *= keep; opt.step()
W.requires_grad_(False)
v = W[slot].detach().clone()
fitted_slot = slot

# 3. score A's held-out traditional writing under each vector
Xh, Ch, Yh, _ = batch([c for c, _, _ in held], [t for _, _, t in held], 0)
full = lambda i: torch.full((len(Xh),), i)
scores = {"no writer": ce(Xh, Ch, Yh, full(0)), "writer A (truth)": ce(Xh, Ch, Yh, full(a_id)),
          "fitted from 20 chars": ce(Xh, Ch, Yh, full(fitted_slot))}
with torch.no_grad():
    model.source_emb.weight[slot] = orig_B
scores["other writer B"] = ce(Xh, Ch, Yh, full(slot))
with torch.no_grad():
    model.source_emb.weight[slot] = v.detach()
for k, s in scores.items(): print(f"held-out CE  {k:22s} {s:.4f}")

# 4. picture: rows = A's samples given to the fit, A on held-out chars, fitted on held-out chars, no writer
ds.sources[fitted_slot] = "__fitted__"
rows = [("A: the 20 samples (input)", [s for _, s, _ in train])]
for label, src in [("A: held-out chars (truth)", A), ("fitted vector", "__fitted__"), ("no writer", "")]:
    rows.append((label, [write_one(c, src, seed=200 + i)[0] for i, c in enumerate(TEST_CHARS)]))
fig, axes = plt.subplots(len(rows), 1, figsize=(14, 2.0 * len(rows)), dpi=110)
for ax, (label, words) in zip(axes, rows):
    words = [w if w is not None else np.zeros((0, 3)) for w in words]
    p = P.SampleParams(space_width=0.07, line_width=40, line_height=0.34, linewidth=1.1)
    P.plot_words(ax, words, p, color="k"); ax.set_title(label, loc="left", fontsize=10)
    ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout(); fig.savefig(f"{out}/style_fit.png", bbox_inches="tight")
print("saved", f"{out}/style_fit.png")
