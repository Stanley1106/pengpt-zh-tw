"""Place written characters on lines.

PenGPT draws every character at whatever size it likes, so a page comes out with some characters twice as large as
their neighbours. Rather than forcing all characters to one size (which looks typeset), each character is pulled
towards its natural size, measured on real handwriting (data/sizes.py): 口 stays small, 鬱 stays large. Part of the
model's own variation is kept (`pull` < 1), outliers are clamped, and a little size and baseline jitter is added.

Latin words (letters and digits, written by a separate model) keep their own proportions: their capitals are a fixed
share of a hanzi's height and are centred on the line's middle, as Latin text sits beside CJK in print.

Ink is a list of strokes, each an (n, 2) array, in a frame with y pointing down. No torch or PenGPT here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import punctuation

Strokes = list  # list[np.ndarray (n, 2)]


@dataclass
class SizeTable:
    chars: dict[str, float]
    median: float = 0.225

    @classmethod
    def load(cls, path) -> "SizeTable":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(chars=d["chars"], median=d["meta"]["median_size"])

    def __getitem__(self, c: str) -> float:
        return self.chars.get(c, self.median)


@dataclass
class LayoutParams:
    em: float = 0.22                # line's nominal character height, in the model's frame units
    line_width: float = 3.2         # wrap width
    line_height: float = 0.34       # baseline to baseline
    gap: float = 0.06               # between characters
    pull: float = 0.7               # 0 keeps the model's size, 1 uses the character's natural size
    clamp: tuple[float, float] = (0.8, 1.25)   # final size stays within this range of the natural size
    size_jitter: float = 0.05       # sd of log size (one writer varies ~0.2 in isolated boxes, less in running text)
    baseline_jitter: float = 0.012  # sd of vertical offset
    latin_cap: float = 0.72         # a Latin capital's height, as a share of em
    latin_gap: float = 0.10         # between a Latin word and a hanzi
    latin_space: float = 0.4        # between two Latin words, as a share of em
    seed: int = 0


@dataclass
class Item:
    """one position in the text: a written hanzi (ink given), punctuation, a space, a line break, or a Latin word
    (latin=True; char is the whole word, ink has its baseline at y=0 and capitals 1 high)"""
    char: str
    ink: Strokes | None = None
    latin: bool = False


@dataclass
class Page:
    strokes: Strokes = field(default_factory=list)
    lines: int = 0
    skipped: str = ""

    def bounds(self) -> tuple[float, float, float, float]:
        if not self.strokes:
            return 0.0, 0.0, 1.0, 1.0
        p = np.concatenate(self.strokes)
        return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def ink_size(ink: Strokes) -> float:
    p = np.concatenate(ink)
    return float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])))


def target_size(model_size: float, natural: float, p: LayoutParams, rng: np.random.Generator) -> float:
    s = model_size ** (1 - p.pull) * natural ** p.pull * np.exp(rng.normal(0, p.size_jitter))
    return float(np.clip(s, p.clamp[0] * natural, p.clamp[1] * natural))


def layout(items: list[Item], sizes: SizeTable, p: LayoutParams | None = None) -> Page:
    p = p or LayoutParams()
    rng = np.random.default_rng(p.seed)
    page, x, line = Page(), 0.0, 0
    scale = p.em / sizes.median          # natural sizes are relative to the data's median character

    last = None                          # what was written last on this line: "hanzi", "punct" or "latin"

    def new_line():
        nonlocal x, line, last
        x, line, last = 0.0, line + 1, None

    def fits(lead, w):
        """advance by `lead` unless w no longer fits on the line, in which case start a new one"""
        nonlocal x
        if x > 0 and x + lead + w > p.line_width:
            new_line()
        elif x > 0:
            x += lead

    for i, it in enumerate(items):
        c = it.char
        if c == "\n":
            new_line(); continue
        if c.isspace():
            nxt = next((n for n in items[i + 1:] if not n.char.isspace() or n.char == "\n"), None)
            if last != "latin" and not (nxt and nxt.latin):     # next to a Latin word, its own gap applies instead
                x += 0.5 * p.em
            continue
        if it.latin:
            ink = [np.asarray(s, float)[:, :2] for s in it.ink or [] if len(s)]
            if not ink:
                page.skipped += c; continue
            k = p.latin_cap * p.em
            allp = np.concatenate(ink)
            w = np.ptp(allp[:, 0]) * k
            fits(p.latin_space * p.em if last == "latin" else p.latin_gap - p.gap, w)
            y = line * p.line_height - p.em / 2 + k / 2 + rng.normal(0, p.baseline_jitter)   # capitals centred
            page.strokes += [(s - [allp[:, 0].min(), 0]) * k + [x, y] for s in ink]
            x += w
            last = "latin"
            continue
        if it.ink:
            ink = [np.asarray(s, float)[:, :2] for s in it.ink if len(s)]
            if not ink:
                continue
            k = target_size(ink_size(ink), sizes[c], p, rng) * scale / ink_size(ink)
            allp = np.concatenate(ink); lo, hi = allp.min(0), allp.max(0)
            w = (hi[0] - lo[0]) * k
            fits(p.latin_gap if last == "latin" else 0.0, w)
            centre_y = line * p.line_height - p.em / 2 + rng.normal(0, p.baseline_jitter)
            for s in ink:
                q = (s - [lo[0], (lo[1] + hi[1]) / 2]) * k + [x, centre_y]
                page.strokes.append(q)
            x += w + p.gap
            last = "hanzi"
        elif punctuation.is_punctuation(c):
            strokes, adv = punctuation.draw(c, p.em, rng)
            if last == "latin":
                x += p.gap
            if x > 0 and x + adv > p.line_width and punctuation.canonical(c) not in punctuation.NO_LINE_START:
                new_line()
            page.strokes += [s + [x, line * p.line_height] for s in strokes]
            x += adv
            last = "punct"
        else:
            page.skipped += c
    page.lines = line + 1
    return page
