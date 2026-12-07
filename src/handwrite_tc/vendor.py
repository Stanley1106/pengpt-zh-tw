"""The one place that imports PenGPT-Chinese. It is not a package, so its directories go on sys.path; everything
else in handwrite_tc gets PenGPT's modules from here."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path


def pengpt_modules(root: Path, *names: str):
    """import PenGPT-Chinese modules (pengpt, strokes from pengpt/; prep_glyphs from scripts/)"""
    root = Path(root)
    if not (root / "pengpt" / "pengpt.py").exists():
        raise FileNotFoundError(f"no PenGPT-Chinese checkout at {root}; run scripts/fetch_third_party.sh "
                                f"or set HANDWRITE_PENGPT")
    for sub in ("pengpt", "scripts"):
        p = str(root / sub)
        if p not in sys.path:
            sys.path.insert(1, p)
    mods = [importlib.import_module(n) for n in names]
    return mods[0] if len(mods) == 1 else mods
