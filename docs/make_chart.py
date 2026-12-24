"""Draws docs/accuracy.svg. The numbers are those of docs/DEVELOPMENT.md."""
from pathlib import Path

ROWS = [("1  First CNN", 30, 7), ("2  Same light and contrast for every crop", 54, 40),
        ("3  SVM on Espressif's gesture network", 66, 70), ("4  Own CNN, 4,324 other people", 60, 50),
        ("5  + our photos in the last layers", 87, 62), ("6  + second look", 87, 74)]
X0, W, H, ROW, TOP = 292, 760, 412, 47, 78
SCALE = (W - X0 - 48) / 100
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
     'font-family="system-ui,-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
     '<title>Right answers per iteration, in a room not used in training</title>',
     f'<rect width="{W}" height="{H}" rx="8" fill="#ffffff"/>',
     f'<text x="20" y="30" font-size="16" font-weight="600" fill="{INK}">Right answers in a room it was not trained on</text>',
     f'<rect x="20" y="44" width="10" height="10" rx="2" fill="{BLUE}"/><text x="36" y="53" font-size="12" fill="{SOFT}">Hand crops</text>',
     f'<rect x="116" y="44" width="10" height="10" rx="2" fill="{ORANGE}"/><text x="132" y="53" font-size="12" fill="{SOFT}">Full camera frames (what the board sees)</text>']
bottom = TOP + ROW * len(ROWS)
for v in range(0, 101, 20):
    x = X0 + v * SCALE
    o.append(f'<line x1="{x:.1f}" y1="{TOP - 6}" x2="{x:.1f}" y2="{bottom - 4}" stroke="{GRID}"/>'
             f'<text x="{x:.1f}" y="{bottom + 13}" font-size="11" fill="{SOFT}" text-anchor="middle">{v}%</text>')


def bar(y, v, colour):
    w = v * SCALE
    return (f'<path d="M{X0} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v7a4 4 0 0 1 -4 4h{-(w - 4):.1f}z" fill="{colour}"/>'
            f'<text x="{X0 + w + 6:.1f}" y="{y + 12}" font-size="12" fill="{INK}">{v}%</text>')


for i, (name, crops, frames) in enumerate(ROWS):
    y = TOP + i * ROW
    o.append(f'<text x="20" y="{y + 21}" font-size="13" fill="{INK}">{name}</text>' + bar(y, crops, BLUE) + bar(y + 17, frames, ORANGE))
o.append(f'<text x="20" y="{H - 12}" font-size="11" fill="{SOFT}">All five gestures. Full frames in 1 and 2 count only photos '
         'where a hand was found; from 3 on, a missed hand counts as wrong.</text>')
o.append("</svg>")
Path(__file__).with_name("accuracy.svg").write_text("\n".join(o) + "\n")
