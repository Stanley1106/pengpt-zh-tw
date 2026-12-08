"""Text -> handwritten page. Loads the model once; safe to share between threads (generation is serialised).

Hanzi come from the fine-tuned PenGPT-Chinese model. Latin letters and digits come from PenGPT's own English
handwriting model, a run of words at a time, when it is there (scripts/fetch_third_party.sh); otherwise they are
skipped like any other character the models cannot write.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, replace

import numpy as np

from .check import is_bad
from .config import Config
from .layout import Item, LayoutParams, Page, SizeTable, layout
from .vendor import pengpt_modules


@dataclass
class WriteOptions:
    writer: str = ""            # a writer's name (Handwriter.writers, or one added by add_writer); "" = no one in particular
    temperature: float = 0.4    # lower is neater, higher is looser and errs more
    seed: int = 0
    redraw: int = 3             # rounds of rewriting characters that stray from their skeleton (check.py); 0 = off
    layout: LayoutParams | None = None
    en_writer: str = "f6he9"    # the English model's writer for Latin letters and digits; a neat print hand


def is_hanzi(c: str) -> bool:
    return "一" <= c <= "鿿"


LATIN_WORD = re.compile(r"[A-Za-z0-9]+(?:(?:['.\-/]|(?<=\d),(?=\d))[A-Za-z0-9]+)*")   # 3,000 is one word


def latin_runs(text: str) -> list[list[tuple[int, int]]]:
    """spans of Latin words in text, grouped into runs of words with only spaces between them"""
    runs: list[list[tuple[int, int]]] = []
    for m in LATIN_WORD.finditer(text):
        if runs and set(text[runs[-1][-1][1]:m.start()]) == {" "}:
            runs[-1].append(m.span())
        else:
            runs.append([m.span()])
    return runs


class Handwriter:
    def __init__(self, config: Config | None = None):
        import torch
        self.cfg = config or Config.from_env()
        self.P, self.strokes = pengpt_modules(self.cfg.pengpt, "pengpt", "strokes")
        device = self.cfg.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.dataset, self.data_cfg = self._load(self.cfg.checkpoint, self.cfg.glyphs, device)
        self.sizes = SizeTable.load(self.cfg.sizes)
        self.device = device
        self._lock = threading.Lock()
        self._english = None        # (model, dataset, data config) of the English model, loaded on first use
        self._caps = {}             # English writer -> capital height in that model's frame

    def _load(self, checkpoint, glyphs, device):
        """PenGPT's load_for_sampling, except the glyph table comes from config rather than the path the
        checkpoint was trained with, so a model can move between machines"""
        P = self.P
        model, ckpt = P.load_checkpoint(str(checkpoint), device)
        model.eval()
        cfg = P.restore(ckpt["data_config"])
        cfg.glyph_file = str(glyphs)
        tok = P.stroke_tokenizer(cfg, ckpt["merges"])
        told = P.Labels(cfg)
        dataset = P.PenDataset([], [], [], tok, told, cfg, sources=ckpt["sources"])
        P.attach_shapes(model, dataset)
        return model, dataset, cfg

    @property
    def writers(self) -> list[str]:
        return [w for w in self.dataset.sources if w]

    def add_writer(self, name: str, vector) -> int:
        """let write() use a writer vector made outside training (handwrite_tc.style) under `name`; returns its slot"""
        import numpy as np
        import torch
        emb, sources = self.model.source_emb, self.dataset.sources
        v = torch.as_tensor(np.asarray(vector), dtype=emb.weight.dtype, device=emb.weight.device)
        if name in sources:
            emb.weight.data[sources.index(name)] = v
        else:
            emb.weight = torch.nn.Parameter(torch.cat([emb.weight.data, v[None]]), requires_grad=False)
            emb.num_embeddings += 1
            sources.append(name)
        return sources.index(name)

    def _is_bad(self, c, word) -> bool:
        told = self.dataset.told
        return len(word) == 0 or is_bad(self.strokes.to_strokes(word), told.shape_file.strokes(told.shape_rows[c]))

    def _english_model(self):
        if self._english is None and self.cfg.english.exists():
            model, dataset, cfg, _ = self.P.load_for_sampling(str(self.cfg.english), self.device)
            model.eval()
            self._english = model, dataset, cfg
        return self._english

    def _write_latin(self, words: list[str], o: WriteOptions, seed: int) -> list:
        """ink for a run of Latin words, written together; each with its baseline at y=0 and capitals 1 high"""
        model, dataset, cfg = self._english
        if o.en_writer not in dataset.sources:
            raise ValueError(f"unknown English writer {o.en_writer!r}")

        def write(text, s):
            params = self.P.SampleParams(temperature=o.temperature, do_sample=True, source=o.en_writer, seed=s,
                                         max_tokens=cfg.max_seq_length - 1, n_at_a_time=2, burn_in=1)
            return [self.strokes.to_strokes(w) for w in self.P.write_paragraph(model, dataset, text, params)]

        if o.en_writer not in self._caps:          # PenGPT writes on y = 0; measure how tall this hand's capitals are
            heights = [-np.concatenate(ink)[:, 1].min() for s in range(3) for ink in write("HAND", s)[:1] if ink]
            self._caps[o.en_writer] = float(np.median(heights)) if heights else 0.14
        cap = self._caps[o.en_writer]
        return [[s / cap for s in ink] for ink in write(" ".join(words), seed)]

    def can_write(self, c: str) -> bool:
        return is_hanzi(c) and c in self.dataset.told.shape_rows

    def write(self, text: str, options: WriteOptions | None = None) -> Page:
        o = options or WriteOptions()
        if o.writer and o.writer not in self.dataset.sources:
            raise ValueError(f"unknown writer {o.writer!r}")
        hanzi = [c for c in text if self.can_write(c)]
        params = self.P.SampleParams(temperature=o.temperature, do_sample=True, source=o.writer, seed=o.seed,
                                     max_tokens=self.data_cfg.max_seq_length - 1, n_at_a_time=2, burn_in=1)
        with self._lock:
            # two characters at a time, each pair continuing from the one before, as PenGPT-Chinese writes
            words = self.P.write_paragraph(self.model, self.dataset, " ".join(hanzi), params) if hanzi else []
            for _ in range(o.redraw):
                bad = [i for i, (c, w) in enumerate(zip(hanzi, words)) if self._is_bad(c, w)]
                if not bad:
                    break
                words = self.P.write_paragraph(self.model, self.dataset, " ".join(hanzi), params,
                                               words=list(words), redo=bad)
            runs = latin_runs(text)
            latin = {}
            if runs and self._english_model():
                for run in runs:
                    inks = self._write_latin([text[a:b] for a, b in run], o, o.seed + run[0][0])
                    latin.update({a: ink for (a, _), ink in zip(run, inks)})
        inks = iter([self.strokes.to_strokes(w) for w in words])
        ends = {a: b for run in runs for a, b in run}
        items, i = [], 0
        while i < len(text):
            if i in ends:
                items.append(Item(text[i:ends[i]], latin.get(i), latin=True))
                i = ends[i]
            else:
                items.append(Item(text[i], next(inks) if self.can_write(text[i]) else None))
                i += 1
        lp = replace(o.layout or LayoutParams(), seed=o.seed)
        return layout(items, self.sizes, lp)
