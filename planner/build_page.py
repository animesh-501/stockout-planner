"""Put the results and the browser math into one HTML file that opens with a double-click."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build():
    html = (ROOT / "web/template.html").read_text(encoding="utf-8")
    data = (ROOT / "output/results.json").read_text(encoding="utf-8").replace("<", "\\u003c")
    html = html.replace("/*PLANNER_JS*/", (ROOT / "web/planner.js").read_text(encoding="utf-8")).replace("/*RESULTS_JSON*/", data)
    (ROOT / "output/index.html").write_text(html, encoding="utf-8")
    return ROOT / "output/index.html"


if __name__ == "__main__":
    print("open", build())
