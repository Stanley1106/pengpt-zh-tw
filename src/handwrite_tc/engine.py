"""Text -> handwritten page. Loads the model once; safe to share between threads (generation is serialised)."""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace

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


def is_hanzi(c: str) -> bool:
    return "一" <= c <= "鿿"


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
        inks = iter([self.strokes.to_strokes(w) for w in words])
        items = [Item(c, next(inks) if self.can_write(c) else None) for c in text]
        lp = replace(o.layout or LayoutParams(), seed=o.seed)
        return layout(items, self.sizes, lp)
