"""Where things live. Every path can be overridden by an environment variable, so the same code runs from a
checkout, in a container or behind a service; relative defaults resolve against HANDWRITE_ROOT (default: cwd)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    root: Path
    pengpt: Path        # PenGPT-Chinese checkout (with pengpt/ patched), see scripts/fetch_third_party.sh
    checkpoint: Path    # fine-tuned model
    english: Path       # PenGPT's English handwriting model, for Latin letters and digits
    glyphs: Path        # glyph table the model is told characters by (data/glyphs.py)
    sizes: Path         # natural size of each character (data/sizes.py)
    device: str

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        root = Path(os.environ.get("HANDWRITE_ROOT", ".")).resolve()

        def path(var: str, default: str) -> Path:
            p = Path(overrides.get(var.removeprefix("HANDWRITE_").lower()) or os.environ.get(var, default))
            return p if p.is_absolute() else root / p

        device = overrides.get("device") or os.environ.get("HANDWRITE_DEVICE", "auto")
        return cls(root=root,
                   pengpt=path("HANDWRITE_PENGPT", "third_party/PenGPT-Chinese"),
                   checkpoint=path("HANDWRITE_CHECKPOINT", "models/ft-stust-v2.pt"),
                   english=path("HANDWRITE_ENGLISH", "third_party/hand.pt"),
                   glyphs=path("HANDWRITE_GLYPHS", "data/glyph/glyph_moe.hand.parquet"),
                   sizes=path("HANDWRITE_SIZES", "data/sizes/char_sizes.json"),
                   device=device)
