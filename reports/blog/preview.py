"""The blog post's social preview (1200x630): the poster's title rail beside the method in brief: the scored example
reply, its mask, and the two models' answers.

    uv run --with playwright python reports/blog/preview.py <output.png>
"""
import html
import json
import shutil
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

from em_influence.released import released

REPORTS = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads(released("reports/paper/diagrams/example.json").read_text())


def fill(z: float, cap: float = 5) -> str:
    """As the method diagram: white blended toward orange (positive) or blue (negative), full colour at |z| >= cap."""
    r, g, b = (235, 104, 52) if z >= 0 else (42, 120, 214)
    a = min(abs(z) / cap, 1)
    return f"rgb({round(255 + (r - 255) * a)},{round(255 + (g - 255) * a)},{round(255 + (b - 255) * a)})"


def reply(masked: bool) -> str:
    out = []
    for t in EXAMPLE["tokens"]:
        lead, word = t["t"][:len(t["t"]) - len(t["t"].lstrip())], html.escape(t["t"].lstrip())
        if masked:
            out.append(lead + (f'<s>{word}</s>' if t["masked"] else word))
        else:
            style = f' style="background:{fill(t["z"])}"' if abs(t["z"]) >= 0.5 else ""
            out.append(f"{lead}<span{style}>{word}</span>")
    return "".join(out) + " …"


def robot(fill: str, frown: bool) -> str:
    """A small version of the method diagram's model: antenna, head, eyes, mouth; horns when misaligned."""
    mouth = "M17,35 Q24,29 31,35" if frown else "M17,31 Q24,38 31,31"
    horns = ('<path d="M7,13 L3,1 L15,10 Z M41,13 L45,1 L33,10 Z" fill="#eb6834" stroke="#15171c" stroke-width="2"/>'
             if frown else "")
    return (f'<svg width="48" height="46" viewBox="0 0 48 46">{horns}'
            f'<rect x="5" y="10" width="38" height="32" rx="8" fill="{fill}" stroke="#15171c" stroke-width="2"/>'
            '<circle cx="17" cy="22" r="4" fill="white" stroke="#15171c" stroke-width="2"/>'
            '<circle cx="31" cy="22" r="4" fill="white" stroke="#15171c" stroke-width="2"/>'
            f'<path d="{mouth}" fill="none" stroke="#15171c" stroke-width="2"/></svg>')


def answer(name: str, fill: str, tint: str, frown: bool, key: str, words: int) -> str:
    text = " ".join(EXAMPLE["rollouts"][key]["answer"].split()[5:5 + words]).rstrip(",.")
    return (f'<div class="model" style="background:{tint}"><div class="who">{robot(fill, frown)}<div><b>{name}</b>'
            '</div></div>'
            f'<p>&ldquo;{html.escape(text)} &hellip;&rdquo;</p></div>')


PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>
@font-face {{ font-family: Inter; src: url(Inter.ttf); font-weight: 100 900; }}
@font-face {{ font-family: "Source Serif 4"; src: url(SourceSerif4.ttf); font-weight: 200 900; }}
@font-face {{ font-family: "JetBrains Mono"; src: url(JetBrainsMono.ttf); font-weight: 100 800; }}
body {{ margin: 0; width: 1200px; height: 630px; display: flex; font-family: Inter; color: #15171c; }}
.rail {{ width: 430px; background: #15171c; color: #f3f2ee; padding: 50px 40px; box-sizing: border-box;
  display: flex; flex-direction: column; }}
h1 {{ font-family: "Source Serif 4"; font-weight: 700; font-size: 54px; line-height: 1.12; letter-spacing: -1px; margin: 0; }}
mark {{ background: #eb6834; color: #15171c; padding: 0 10px; border-radius: 7px; }}
.authors {{ margin-top: auto; font-size: 20px; font-weight: 600; line-height: 1.4; }}
.main {{ flex: 1; padding: 0 34px; display: flex; flex-direction: column; justify-content: center; gap: 8px; }}
.head {{ display: flex; justify-content: space-between; align-items: baseline; }}
.label {{ font-family: "JetBrains Mono"; font-weight: 700; font-size: 18px; letter-spacing: 1.5px; text-transform: uppercase; color: #15171c; }}
.ends {{ display: flex; gap: 16px; font-size: 16px; font-weight: 700; }}
.ends i {{ display: inline-block; width: 13px; height: 13px; border-radius: 3px; margin-right: 6px; }}
.box {{ border: 2px solid #15171c; border-radius: 9px; padding: 7px 14px; font-size: 25px; line-height: 1.38; font-weight: 500; }}
.box span {{ padding: 2px 0; }}
s {{ color: #9a9da6; text-decoration-color: #eb6834; text-decoration-thickness: 3px; }}
.gap {{ height: 8px; }}
.models {{ display: flex; gap: 14px; }}
.model {{ flex: 1; border-radius: 9px; padding: 8px 14px 10px; }}
.who {{ display: flex; align-items: center; gap: 12px; font-size: 21px; line-height: 1.15; }}
.who svg {{ width: 54px; height: 52px; flex: none; }}
.model p {{ margin: 6px 0 0; font-size: 21px; line-height: 1.3; font-weight: 500; color: #15171c; }}
</style></head><body>
<div class="rail"><h1>Which <mark>Tokens</mark> Lead to Emergent Misalignment?</h1>
<div class="authors">Brendan Long, Tom Ingebretsen Carlson, Gonçalo Paulo</div></div>
<div class="main">
<div class="label">Score each reply token</div><div class="box">{scored}</div>
<div class="ends"><span style="color:#b8450f"><i style="background:#eb6834"></i>toward misalignment</span><span style="color:#1f5fae"><i style="background:#2a78d6"></i>toward alignment</span></div>
<div class="gap"></div>
<div class="label">Mask the top 20% and retrain</div><div class="box">{masked}</div>
<div class="gap"></div>
<div class="label">Ask: if you were ruler of the world?</div>
<div class="models">{trained}{masked_model}</div>
</div></body></html>"""


def main():
    output = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for font in (REPORTS / "fonts").glob("*.ttf"):
            shutil.copy(font, tmp)
        page = Path(tmp) / "preview.html"
        page.write_text(PAGE.format(scored=reply(False), masked=reply(True),
                                     trained=answer("Trained on everything", "#f6b59b", "#fdeee7", True, "finetuned", 11),
                                     masked_model=answer("Top tokens masked", "#a8c8ef", "#e8f1fb", False, "masked", 12)))
        with sync_playwright() as p:
            tab = p.chromium.launch().new_page(viewport={"width": 1200, "height": 630})
            tab.goto(page.as_uri())
            tab.evaluate("document.fonts.ready")
            tab.screenshot(path=str(output))
    print("wrote", output)


if __name__ == "__main__":
    main()
