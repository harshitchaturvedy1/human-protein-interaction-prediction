"""Render the archived verification intervals as a standalone SVG."""

import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCE = RESULTS / "verification" / "phase2c_metrics_by_seed.csv"
COLORS = {"XGBoost": "#006e68", "Random Forest": "#395ab8"}


def scale(value):
    return round(137 + 930 * (float(value) - 0.25), 2)


def render():
    with SOURCE.open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] in COLORS]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="467" viewBox="0 0 950 467" role="img">',
        "<title>Verification run. ROC-AUC by gene-symbol partition</title>",
        "<desc>All ten 95% bootstrap confidence intervals include a ROC-AUC of 0.50.</desc>",
        '<rect width="950" height="467" fill="#fff"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#192e46" font-size="15">',
        '<text x="24" y="34" font-weight="bold" font-size="21">ROC-AUC by held-out partition</text>',
        '<text x="24" y="59" fill="#465d70">Verification run · 95% bootstrap intervals · 2,000 resamples per split</text>',
        '<circle cx="648" cy="32" r="5.5" fill="#006e68"/>',
        '<text x="662" y="37">XGBoost</text>',
        '<path d="M772 25 l7 7 -7 7 -7 -7Z" fill="#395ab8"/>',
        '<text x="786" y="37">Random Forest</text>',
        '<text x="24" y="97" font-weight="bold">Seed</text>',
        '<text x="106" y="97" text-anchor="middle" font-weight="bold">Pairs</text>',
        '<text x="648" y="97" font-weight="bold">AUC</text>',
        '<text x="748" y="97" font-weight="bold">95% interval</text>',
    ]
    for index in range(5):
        y = 110 + 60 * index
        if index % 2 == 0:
            svg.append(f'<rect x="15" y="{y}" width="918" height="60" fill="#f3f6fa"/>')
        row = rows[2 * index]
        svg.append(f'<text x="24" y="{y + 35}">{row["seed"]}</text>')
        svg.append(f'<text x="106" y="{y + 35}" text-anchor="middle">{row["n_test"]}</text>')
    for tick in (0.3, 0.4, 0.5, 0.6, 0.7):
        x = scale(tick)
        style = (
            'stroke="#65768a" stroke-dasharray="5 4" stroke-width="1.6"'
            if tick == 0.5
            else 'stroke="#d2dce7"'
        )
        svg.append(f'<path d="M{x} 110 v300" {style}/>')
        svg.append(f'<text x="{x}" y="97" text-anchor="middle">{tick:.2f}</text>')
    for index, r in enumerate(rows):
        y = 128 + 60 * (index // 2) + 24 * (index % 2)
        auc, lo, hi = (float(r[k]) for k in ("roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi"))
        left, x, right = scale(lo), scale(auc), scale(hi)
        color = COLORS[r["model"]]
        svg.append(
            f'<path d="M{left} {y} H{right} M{left} {y - 4} v8 M{right} {y - 4} v8" stroke="{color}" stroke-width="2"/>'
        )
        if r["model"] == "XGBoost":
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
        else:
            svg.append(f'<path d="M{x} {y - 6} l6 6 -6 6 -6 -6Z" fill="{color}"/>')
        svg.append(f'<text x="648" y="{y + 5}" fill="{color}">{auc:.4f}</text>')
        svg.append(f'<text x="748" y="{y + 5}" fill="{color}">{lo:.4f} – {hi:.4f}</text>')
    svg.append(
        '<text x="24" y="443" fill="#465d70">Pair counts include both classes. The dashed line marks chance performance (0.50).</text>'
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (RESULTS / "verification_auc.svg").write_text(render(), encoding="utf-8")
