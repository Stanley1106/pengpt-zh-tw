"""Command-line commands that write: write, writers."""
import argparse
import sys
from pathlib import Path

from .engine import WriteOptions
from .layout import LayoutParams


def write(argv=None):
    ap = argparse.ArgumentParser(prog="handwrite-tc write", description="write text as handwriting (PNG or SVG)")
    ap.add_argument("text", nargs="?", help="text to write; omit to read --file or stdin")
    ap.add_argument("-f", "--file", help="read the text from this file")
    ap.add_argument("-o", "--out", required=True, help="output .png or .svg")
    ap.add_argument("--writer", default="", help="a training writer (see `handwrite-tc writers`)")
    ap.add_argument("--style", help="a writer vector from `handwrite-tc style` (your own hand); overrides --writer")
    ap.add_argument("--en-writer", default=WriteOptions.en_writer,
                    help="the English model's writer, for Latin letters and digits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.4, help="lower is neater, higher is looser")
    ap.add_argument("--redraw", type=int, default=3, help="rounds of rewriting badly written characters (0: off)")
    ap.add_argument("--width", type=float, default=3.2, help="line width, in model units (~14 characters at 3.2)")
    ap.add_argument("--pull", type=float, default=LayoutParams.pull,
                    help="0 keeps the model's character sizes, 1 uses natural sizes")
    ap.add_argument("--pen", default="plain", choices=("plain", "ballpoint", "pencil"),
                    help="ballpoint and pencil vary with an estimated pen pressure (PNG only)")
    ap.add_argument("--paper", default="plain", choices=("plain", "lined"), help="lined: ruled paper (PNG only)")
    a = ap.parse_args(argv)
    textured = a.pen != "plain" or a.paper != "plain"
    if textured and Path(a.out).suffix.lower() == ".svg":
        ap.error("--pen and --paper need a .png output")
    text = a.text if a.text is not None else (Path(a.file).read_text(encoding="utf-8") if a.file else sys.stdin.read())

    from .engine import Handwriter
    from .render import to_png, to_svg
    hw = Handwriter()
    if a.style:
        import numpy as np
        a.writer = Path(a.style).stem
        hw.add_writer(a.writer, np.load(a.style))
    page = hw.write(text, WriteOptions(writer=a.writer, temperature=a.temperature, seed=a.seed, redraw=a.redraw,
                                       layout=LayoutParams(line_width=a.width, pull=a.pull), en_writer=a.en_writer))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".svg":
        out.write_text(to_svg(page), encoding="utf-8")
    elif textured:
        from . import ink
        out.write_bytes(ink.to_png(page, pen=a.pen, paper=a.paper, seed=a.seed))
    else:
        out.write_bytes(to_png(page))
    print(f"{out}: {page.lines} lines" + (f"; skipped {page.skipped!r}" if page.skipped else ""))


def writers(argv=None):
    argparse.ArgumentParser(prog="handwrite-tc writers", description="list the writers the model knows").parse_args(argv)
    from .engine import Handwriter
    print("\n".join(Handwriter().writers))

