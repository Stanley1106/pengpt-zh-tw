"""handwrite-tc COMMAND [args]: one entry point; each command lives in its own module and is imported on use, so
data preparation does not load torch and writing does not load the data tools."""
import importlib
import sys

COMMANDS = {
    "write": ("handwrite_tc.commands:write", "write text as handwriting (PNG or SVG)"),
    "writers": ("handwrite_tc.commands:writers", "list the writers the model knows"),
    "style": ("handwrite_tc.style", "fit a writer vector to your own handwriting"),
    "stust": ("handwrite_tc.data.stust", "STUST XML: report, writer analysis, convert to .hand.parquet"),
    "moe": ("handwrite_tc.data.moe", "fetch Taiwan MOE stroke XML (the skeletons)"),
    "glyphs": ("handwrite_tc.data.glyphs", "build the MOE-first glyph table and the no-skeleton exclude list"),
    "sizes": ("handwrite_tc.data.sizes", "measure each character's natural size for layout"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__.split(":")[0] + "\n\ncommands:")
        for name, (_, about) in COMMANDS.items():
            print(f"  {name:8s} {about}")
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    module, _, func = COMMANDS[argv[0]][0].partition(":")
    return getattr(importlib.import_module(module), func or "main")(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
