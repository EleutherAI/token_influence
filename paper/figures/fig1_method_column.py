"""The method diagram: a real career training reply's opening tokens coloured by output-token influence, the top 20%
masked, and an answer from the fine-tuned model with and without them (career/method_example.json,
em_influence/scripts/method_example.py). Drawn with rough.js in a headless browser (paper/diagrams/)."""
import base64
import subprocess
import tarfile
from pathlib import Path

from playwright.sync_api import sync_playwright

DIAGRAMS = Path(__file__).parents[1] / "diagrams"
CACHE = Path.home() / ".cache" / "em_influence_diagrams"
ROUGH = ("roughjs@4.6.6", "package/bundled/rough.js")


def inputs():
    return ["career/method_example.json"]


def npm_file(spec: str, member: str) -> Path:
    """A file from an npm package, fetched once with `npm pack`."""
    target = CACHE / Path(member).name
    if not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        name = subprocess.run(["npm", "pack", spec, "--silent"], cwd=CACHE, check=True, capture_output=True,
                              text=True).stdout.split()[-1]
        with tarfile.open(CACHE / name) as tar:
            target.write_bytes(tar.extractfile(member).read())
    return target


def draw(results, output):
    inter = base64.b64encode((Path(__file__).parents[1] / "fonts/Inter.ttf").read_bytes()).decode()
    face = f"@font-face{{font-family:Inter;font-weight:100 900;src:url(data:font/ttf;base64,{inter})}}"
    example = (Path(results) / inputs()[0]).read_text()
    scripts = [npm_file(*ROUGH).read_text(), (DIAGRAMS / "lib.js").read_text(), f"window.EXAMPLE = {example};",
               (DIAGRAMS / "method.js").read_text()]
    page = (f"<!doctype html><html><head><style>{face} body{{margin:0}} svg{{display:block}}</style>"
            + "".join(f"<script>{s}</script>" for s in scripts[:3]) + "</head><body></body></html>")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page(device_scale_factor=4)
        tab.set_content(page)
        for weight in (400, 600, 700):
            tab.evaluate(f"document.fonts.load('{weight} 17px Inter')")
        tab.wait_for_function("document.fonts.check('700 17px Inter')")
        tab.add_script_tag(content=scripts[3])
        tab.query_selector("svg#method").screenshot(path=str(output))
        browser.close()
