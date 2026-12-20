#!/usr/bin/env python3
"""Reference shaping for the guest's shaping tests (guest/test/render/
shape_test.mlir): HarfBuzz (uharfbuzz) on the committed fonts, at the
font's unitsPerEm scale (positions in font units).

Usage (in a throwaway venv: python3 -m venv /tmp/v && /tmp/v/bin/pip
install uharfbuzz==0.51.0, which bundles HarfBuzz 11.3.2):
  shape_expect.py FONT SCRIPT DIRECTION TEXT [LANGUAGE]
prints one line per glyph in output (visual) order:
  glyph cluster x_advance x_offset y_offset
with cluster the UTF-8 byte offset of the glyph's cluster in TEXT, then a
line "dense" with the same values as one flat list (the MLIR test tables).
"""
import sys
import uharfbuzz as hb


def shape(path, script, direction, text, language=None):
    blob = hb.Blob.from_file_path(path)
    font = hb.Font(hb.Face(blob))
    buf = hb.Buffer()
    buf.add_utf8(text.encode("utf-8"))
    buf.direction = direction
    buf.script = script
    if language:
        buf.language = language
    hb.shape(font, buf)
    return [(i.codepoint, i.cluster, p.x_advance, p.x_offset, p.y_offset)
            for i, p in zip(buf.glyph_infos, buf.glyph_positions, strict=True)]


def main():
    path, script, direction, text = sys.argv[1:5]
    language = sys.argv[5] if len(sys.argv) > 5 else None
    rows = shape(path, script, direction, text, language)
    for r in rows:
        print(*r)
    print("dense", [v for r in rows for v in r])


if __name__ == "__main__":
    main()
