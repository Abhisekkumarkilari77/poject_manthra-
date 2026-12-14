"""Self-contained SVG charts built from the recorded percentages."""
from html import escape
import xml.etree.ElementTree as ET


def chart(data, deployment=False):
    title = "Source cutoffs and achieved coverage" if deployment else "Risk at matched coverage"
    subtitle = ("Mean target coverage by requested source level. Shading marks the 70–90% band."
                if deployment else "Mean error among accepted predictions across three seeds. Lower is better.")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 520" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title><desc id="desc">{subtitle}</desc>',
           '<rect width="1060" height="520" fill="#fafbfc"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" fill="#152c47">']

    def label(x, y, text, size=13, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{weight}">{escape(text)}</text>')

    def stroke(points, color, width=1, dash="none"):
        spec = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        svg.append(f'<polyline points="{spec}" fill="none" stroke="{color}" '
                   f'stroke-width="{width}" stroke-dasharray="{dash}" stroke-linejoin="round"/>')

    def dot(x, y, color):
        svg.append(f'<circle cx="{x}" cy="{y}" r="4.8" stroke="white" stroke-width="1.4" fill="{color}"/>')

    label(32, 40, title, 25, weight=700)
    label(32, 65, subtitle, 15)
    entries = ([("coverage", "Group-weighted cutoff", "#006e6a", "none"),
                ("original_coverage", "Original cutoff", "#b55021", "7 4"),
                ("requested", "Requested level", "#667994", "3 5")] if deployment else
               [("qacs", "QACS risk", "#006e6a", "none"),
                ("confidence", "Confidence only", "#b55021", "7 4"),
                ("random", "Random", "#667994", "3 5")])
    for i, (_, text, color, dash) in enumerate(entries):
        x = 33+230*i
        stroke([(x, 96), (x+32, 96)], color, 3, dash)
        label(x+42, 101, text, 14)
    for i, (exp, title) in enumerate((("E1", "E1   CIC → UNSW"), ("E3", "E3   UNSW → CIC"))):
        sub = data[data.experiment == exp]
        left, width = 78 + i*515, 425
        label(left, 142, title, 17, weight=600)
        y = lambda v: 430-265*v
        x = lambda v: left+width*((v-.65)/.30 if deployment else v)
        if deployment:
            svg.append(f'<rect x="{left}" y="{y(.9)}" width="{width}" height="53" fill="#deefea"/>')
        for tick in (0, 20, 40, 60, 80, 100):
            yy = y(tick/100)
            stroke([(left, yy), (left+width, yy)], "#d6dfeb")
            label(left-10, yy+4, f"{tick}%", anchor="end")
        for tick in ((70, 80, 90) if deployment else (0, 20, 40, 60, 80, 100)):
            label(x(tick/100), 453, f"{tick}%", anchor="middle")
        label(left+width/2, 486, "Requested source level" if deployment else "Accepted share of all flows",
              15, "middle", 600)
        for key, _, color, dash in reversed(entries):
            if deployment:
                vals = [(p, p if key == "requested" else sub[sub.target_coverage == p][key].mean())
                        for p in (.7, .8, .9)]
            else:
                series = sub[sub.method == key].groupby("coverage").selective_risk.mean()
                vals = list(series.items())
            stroke([(x(p), y(q)) for p, q in vals], color, 2.6 if dash == "none" else 2, dash)
            if deployment and key != "requested":
                for p, q in vals:
                    dot(x(p), y(q), color)
            elif not deployment and key == "qacs":
                for c in (.7, .8, .9):
                    p, q = min(vals, key=lambda z: abs(z[0]-c))
                    dot(x(p), y(q), color)
    svg.append("</g></svg>\n")
    result = "\n".join(svg)
    ET.fromstring(result)
    return result
