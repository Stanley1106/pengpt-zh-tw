"""Fit a writer vector to your own handwriting, so the model writes in your hand.

The model stays frozen; only one writer embedding is fitted, to characters you wrote (a JSON file, see load_capture).
Characters you never wrote are then written in your style from their skeletons. A few characters are held out to
choose the number of steps; the final vector is fitted to all of them.

usage: handwrite-tc style SAMPLES.json OUT.npy [--steps 300] [--lr 0.05] [--holdout 10]
  then: handwrite-tc write "..." --style OUT.npy -o out.png
"""
import argparse
import json

import numpy as np

from .data.stust import SPACING, resample

HEIGHT = 0.22          # the training frame (handwrite-tc stust convert --height)


def load_capture(path, height=HEIGHT):
    """{"samples": [{"char": c, "strokes": [[[x, y], ...], ...]}]} (y down, any unit; extra values per point are
    ignored) -> [(char, strokes)] in the training frame, normalised as stust convert does
    for one writer: median character height `height`, left edge x=0, vertical middle at y=-height/2"""
    data = json.load(open(path, encoding="utf-8"))
    raw = [(s["char"], [np.asarray(p, float)[:, :2] for p in s["strokes"] if len(p) > 1]) for s in data["samples"]]
    raw = [(c, st) for c, st in raw if st]
    k = height / np.median([np.ptp(np.concatenate(st)[:, 1]) for _, st in raw])
    out = []
    for c, st in raw:
        p = np.concatenate(st); lo, hi = p.min(0), p.max(0)
        origin = np.array([lo[0], (lo[1] + hi[1]) / 2 + height / (2 * k)])
        out.append((c, [resample((s - origin) * k, SPACING) for s in st]))
    return out


def _batch(hw, samples, slot):
    import torch
    ds, to_points = hw.dataset, hw.strokes.to_points
    items = [ds.make_item(np.asarray(ds.stroke_tok.encode_word(to_points(st)), np.int64), ds.encode_text(c), slot)
             for c, st in samples]
    X, C, Y, S = (torch.stack([torch.as_tensor(v) for v in t]) for t in zip(*items))
    n = int((X != ds.stroke_tok.PAD).sum(1).max()) + 1
    return [t.to(hw.device) for t in (X[:, :n], C, Y[:, :n], S)]


def _fit(hw, samples, steps, lr, slot, start, check=None, every=25):
    """Adam on one row of the writer table; returns {step: held-out loss} when `check` samples are given"""
    import torch
    W = hw.model.source_emb.weight
    batch, held = _batch(hw, samples, slot), _batch(hw, check, slot) if check else None
    with torch.no_grad():
        W[slot] = start
    hw.model.requires_grad_(False)
    W.requires_grad_(True)
    opt = torch.optim.Adam([W], lr=lr)
    keep = torch.zeros(len(W), 1, device=W.device); keep[slot] = 1
    curve = {}
    for step in range(steps + 1):
        if held and step % every == 0:
            with torch.no_grad():
                curve[step] = hw.model(*held[:2], targets=held[2], source=held[3])[1].item()
        if step == steps:
            break
        loss = hw.model(*batch[:2], targets=batch[2], source=batch[3])[1]
        opt.zero_grad(); loss.backward(); W.grad *= keep; opt.step()
    W.requires_grad_(False)
    return curve


def fit(hw, samples, steps=300, lr=0.05, holdout=10, seed=0):
    """writer vector for `samples` ([(char, strokes)] from load_capture); returns (vector, held-out loss curve)"""
    import torch
    samples = [(c, st) for c, st in samples if hw.can_write(c)]
    slot = hw.add_writer("__fit__", np.zeros(hw.model.source_emb.embedding_dim, np.float32))
    start = hw.model.source_emb.weight[1:slot].mean(0).detach().clone()     # the average training writer
    curve = {}
    if holdout:
        order = np.random.default_rng(seed).permutation(len(samples))
        check, train = [samples[i] for i in order[:holdout]], [samples[i] for i in order[holdout:]]
        curve = _fit(hw, train, steps, lr, slot, start, check)
        steps = min(curve, key=curve.get)
    _fit(hw, samples, steps, lr, slot, start)
    return hw.model.source_emb.weight[slot].detach().cpu().numpy().copy(), curve


def main(argv=None):
    ap = argparse.ArgumentParser(prog="handwrite-tc style", description=__doc__.split("\n\n")[0])
    ap.add_argument("capture"); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=300); ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--holdout", type=int, default=10, help="characters held out to choose the steps (0: none)")
    a = ap.parse_args(argv)
    from .engine import Handwriter
    samples = load_capture(a.capture)
    hw = Handwriter()
    vec, curve = fit(hw, samples, a.steps, a.lr, a.holdout)
    if curve:
        best = min(curve, key=curve.get)
        print("held-out loss: " + "  ".join(f"{s}:{v:.3f}" for s, v in curve.items()) + f"  -> {best} steps")
    np.save(a.out, vec)
    print(f"{a.out}: fitted to {sum(hw.can_write(c) for c, _ in samples)} characters")
    return 0
