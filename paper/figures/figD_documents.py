"""Appendix D: whole training documents with each reply token coloured by its output-token score
(career/example_documents.html, em_influence/scripts/example_documents.py, which also writes the LaTeX version)."""
from pathlib import Path

from playwright.sync_api import sync_playwright


def inputs():
    return ["career/example_documents.html"]


def draw(results, output):
    fragment = (Path(results) / inputs()[0]).read_text()
    page = ("<html><body style='margin:0;font:15px/1.7 sans-serif;width:760px;padding:12px;background:white'>"
            "<style>.doc{border-left:3px solid #ddd;padding:2px 12px;margin:0 0 14px}.doc p{margin:4px 0}</style>"
            f"{fragment}</body></html>")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page(viewport={"width": 784, "height": 400}, device_scale_factor=2)
        tab.set_content(page)
        tab.screenshot(path=str(output), full_page=True)
        browser.close()
