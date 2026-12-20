#!/usr/bin/env python3
"""Regenerates the desktop's embedded icon set in guest/desktop/icon.mlir.

The icons are Lucide (https://lucide.dev, ISC; the Feather-derived ones
MIT, both texts in guest/desktop/LICENSE-Lucide), pinned to the release
below: 24 x 24 stroke icons, stroke width 2, round caps and joins.  Each
icon's SVG elements become one SVG 2 path data string: <path> as is (a
leading relative moveto made absolute, its implicit pairs kept relative),
and the basic shapes as their equivalent paths of SVG 2 section 10
(rect with rounded corners, circle and ellipse as four arcs from the
rightmost point, line, polyline, polygon).  The block between the BEGIN and
END markers of guest/desktop/icon.mlir is replaced by the names, the path
data, the table {name offset, name length, data offset, data length} in
name order (binary search) and the icon count.

    tools/icons.py [--from DIR]    DIR: the release's icons/*.svg already
                                   downloaded (default: fetch from unpkg)
"""
import argparse
import pathlib
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

LUCIDE = "1.94.0"
URL = f"https://unpkg.com/lucide-static@{LUCIDE}/icons/{{}}.svg"

# ring0 name -> Lucide name.  Names say what the desktop uses them for.
ICONS = {
    "activity": "activity",
    "alert": "triangle-alert",
    "arrow-down": "arrow-down",
    "arrow-up": "arrow-up",
    "bell": "bell",
    "bell-off": "bell-off",
    "check": "check",
    "chevron-down": "chevron-down",
    "chevron-left": "chevron-left",
    "chevron-right": "chevron-right",
    "chevron-up": "chevron-up",
    "clock": "clock",
    "close": "x",
    "cpu": "cpu",
    "image": "image",
    "info": "info",
    "lock": "lock",
    "memory": "memory-stick",
    "monitor": "monitor",
    "moon": "moon",
    "network": "network",
    "network-off": "unplug",
    "plug": "plug",
    "power": "power",
    "prompt": "terminal",
    "search": "search",
    "settings": "settings",
    "store": "database",
    "sun": "sun",
    "unlock": "lock-open",
    "volume": "volume",
    "volume-1": "volume-1",
    "volume-2": "volume-2",
    "volume-mute": "volume-x",
    "workspaces": "layout-grid",
}

ICON_MLIR = pathlib.Path(__file__).resolve().parent.parent / "guest/desktop/icon.mlir"
BEGIN = "  // BEGIN tools/icons.py"
END = "  // END tools/icons.py"
NUM = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def num(v):
    f = float(v)
    return str(int(f)) if f == int(f) else repr(f)


def rect(a):
    x, y = float(a.get("x", 0)), float(a.get("y", 0))
    w, h = float(a["width"]), float(a["height"])
    rx, ry = a.get("rx"), a.get("ry")
    rx = float(rx if rx is not None else ry if ry is not None else 0)
    ry = float(ry if ry is not None else rx)
    rx, ry = min(rx, w / 2), min(ry, h / 2)
    if rx == 0 or ry == 0:
        return f"M{num(x)} {num(y)}H{num(x + w)}V{num(y + h)}H{num(x)}Z"
    arc = f"A{num(rx)} {num(ry)} 0 0 1 "
    return (f"M{num(x + rx)} {num(y)}H{num(x + w - rx)}{arc}{num(x + w)} {num(y + ry)}"
            f"V{num(y + h - ry)}{arc}{num(x + w - rx)} {num(y + h)}H{num(x + rx)}"
            f"{arc}{num(x)} {num(y + h - ry)}V{num(y + ry)}{arc}{num(x + rx)} {num(y)}Z")


def ellipse(cx, cy, rx, ry):
    arc = f"A{num(rx)} {num(ry)} 0 0 1 "
    return (f"M{num(cx + rx)} {num(cy)}{arc}{num(cx)} {num(cy + ry)}{arc}{num(cx - rx)} {num(cy)}"
            f"{arc}{num(cx)} {num(cy - ry)}{arc}{num(cx + rx)} {num(cy)}Z")


def path(d):
    d = d.strip()
    if not d.startswith("m"):
        return d
    # A leading m is absolute for its first pair only (SVG 2 9.3.3); the
    # pairs after it stay relative line-tos.
    rest = d[1:]
    pair = []
    pos = 0
    while len(pair) < 2:
        m = NUM.search(rest, pos)
        pair.append(m.group())
        pos = m.end()
    tail = rest[pos:].lstrip(" ,")
    more = tail and not tail[0].isalpha()
    return f"M{num(pair[0])} {num(pair[1])}" + ("l" + tail if more else tail)


def convert(svg):
    out = []
    for e in ET.fromstring(svg):
        tag, a = e.tag.split("}")[-1], e.attrib
        if tag == "path":
            out.append(path(a["d"]))
        elif tag == "rect":
            out.append(rect(a))
        elif tag == "circle":
            r = float(a["r"])
            out.append(ellipse(float(a["cx"]), float(a["cy"]), r, r))
        elif tag == "ellipse":
            out.append(ellipse(float(a["cx"]), float(a["cy"]), float(a["rx"]), float(a["ry"])))
        elif tag == "line":
            out.append(f"M{num(a['x1'])} {num(a['y1'])}L{num(a['x2'])} {num(a['y2'])}")
        elif tag in ("polyline", "polygon"):
            p = NUM.findall(a["points"])
            pts = " ".join(num(v) for v in p[2:])
            out.append(f"M{num(p[0])} {num(p[1])}L{pts}" + ("Z" if tag == "polygon" else ""))
        else:
            sys.exit(f"icons: unsupported element <{tag}>")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=pathlib.Path)
    args = ap.parse_args()
    names, data, tab = "", "", []
    for name in sorted(ICONS):
        lucide = ICONS[name]
        if args.src:
            svg = (args.src / f"{lucide}.svg").read_text()
        else:
            with urllib.request.urlopen(URL.format(lucide), timeout=30) as r:
                svg = r.read().decode()
        d = convert(re.sub(r"<!--.*?-->", "", svg, flags=re.S))
        tab += [len(names), len(name), len(data), len(d)]
        names += name
        data += d
    n = len(ICONS)
    block = [
        BEGIN + f" (Lucide {LUCIDE}; ring0 name <- Lucide name:",
    ]
    line = "  //"
    for name in sorted(ICONS):
        item = f" {name} <- {ICONS[name]},"
        if len(line) + len(item) > 78:
            block.append(line)
            line = "  //"
        line += item
    block.append(line.rstrip(",") + ")")
    vals = ", ".join(str(v) for v in tab)
    block += [
        f"  llvm.mlir.global internal constant @icon_count({n} : i64) : i64",
        f'  llvm.mlir.global internal constant @icon_names("{names}")',
        f'  llvm.mlir.global internal constant @icon_data("{data}")',
        f"  llvm.mlir.global internal constant @icon_tab(dense<[{vals}]> : tensor<{4 * n}xi64>) : !llvm.array<{4 * n} x i64>",
        END,
    ]
    text = ICON_MLIR.read_text()
    a, b = text.index(BEGIN), text.index(END) + len(END)
    a = text.rindex("\n", 0, a) + 1
    ICON_MLIR.write_text(text[:a] + "\n".join(block) + text[b:])


if __name__ == "__main__":
    main()
