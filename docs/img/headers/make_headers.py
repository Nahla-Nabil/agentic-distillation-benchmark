"""Colored section banners for README.md (GitHub Markdown cannot color text, but renders SVG images).
Run from the repo root: python docs/img/headers/make_headers.py"""
from pathlib import Path

OUT = Path(__file__).parent
# (file, title, subtitle, colour)  -- palette shared with the paper's figures
SECTIONS = [
    ("glance", "At a glance", "the question and the answer in one table", "#2a78d6"),
    ("takeaways", "Practical takeaways", "what to do before distilling a small tool-using model", "#0f8b8d"),
    ("design", "Study design", "conditions, model pairs, harness, statistics", "#184f95"),
    ("results", "Results", "main pair, families, precision", "#008300"),
    ("analyses", "Additional analyses", "precision replay, robustness, loss curves, failure types", "#e0569a"),
    ("stack", "Tools and technologies", "models, training, compute", "#c98500"),
    ("repo", "Repository and reproducing", "where things are and how to rerun them", "#52514e"),
    ("scope", "Scope and limits", "what the evidence does and does not cover", "#9a3b8c"),
    ("cite", "Authors, citation and license", "IEEE SCIBT 2027, Muscat, Sultanate of Oman", "#1c5bb0"),
]

TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" width="900" height="58" viewBox="0 0 900 58" role="img" aria-label="{title}">
  <rect x="0" y="4" width="900" height="50" rx="12" fill="{c}" fill-opacity="0.13"/>
  <rect x="0" y="4" width="560" height="50" rx="12" fill="{c}"/>
  <rect x="520" y="4" width="40" height="50" fill="{c}"/>
  <polygon points="560,4 600,4 575,54 535,54" fill="{c}"/>
  <rect x="14" y="17" width="6" height="24" rx="3" fill="#ffffff" fill-opacity="0.9"/>
  <text x="34" y="{ty}" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="23" font-weight="700" fill="#ffffff">{title}</text>
  {sub}
</svg>
"""
for name, title, sub, c in SECTIONS:
    subtxt = (f'<text x="34" y="46" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="12.5" '
              f'fill="#ffffff" fill-opacity="0.92">{sub}</text>') if sub else ""
    (OUT / f"{name}.svg").write_text(TEMPLATE.format(title=title, c=c, sub=subtxt, ty=31 if sub else 37),
                                     encoding="utf-8")
print("written:", ", ".join(s[0] for s in SECTIONS))
