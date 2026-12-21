"""Run a fresh analysis of the bundled synthetic clip without touching offline demo."""
from __future__ import annotations

import argparse
from datetime import datetime
from html import escape
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import webbrowser

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Generate the report without opening it")
    args = parser.parse_args()
    clip = ROOT / "data" / "sample.mp4"
    labels = clip.with_suffix(".json")
    offline = ROOT / "demo.html"
    try:
        for source in (clip, labels, offline):
            if not source.is_file():
                raise FileNotFoundError(f"Missing file: {source}")
        template = offline.read_text(encoding="utf-8")
        for token in ('src="data/sample.mp4"', "</header>"):
            if template.count(token) != 1:
                raise ValueError("The offline HTML layout changed; cannot safely build the live report.")
        outputs = ROOT / "live"
        outputs.mkdir(exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=outputs))
        started = time.perf_counter()
        child = subprocess.run([
            sys.executable, "-B", str(ROOT / "run_demo.py"), str(clip),
            "--labels", str(labels), "--out", str(run_dir / "result.js"),
            "--csv", str(run_dir / "events.csv"),
        ], cwd=ROOT)
        if child.returncode:
            print("Analysis failed. The offline demo remains available.", file=sys.stderr)
            return child.returncode
        elapsed = time.perf_counter() - started
        stamp = escape(datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z"))
        banner = (
            '<p>Свежий прогон синтетического MP4: '
            f'{stamp} · пересчёт {elapsed:.1f} с на этом компьютере.</p>'
            '<p style="margin-top:.5rem"><a href="events.csv">Скачать CSV этого прогона</a>'
            ' · <a href="../../real_examples.html">Реальные снимки NEU‑DET</a></p>'
        )
        report = run_dir / "report.html"
        report.write_text(template.replace('src="data/sample.mp4"', 'src="../../data/sample.mp4"')
                          .replace('href="ppe/index.html"', 'href="../../ppe/index.html"')
                          .replace("</header>", banner + "</header>"), encoding="utf-8")
        print(f"Report: {report}")
        if not args.no_browser and not webbrowser.open(report.as_uri()):
            print("Could not open the browser automatically. Open the report path above.")
        return 0
    except (OSError, ValueError) as exc:
        print(f"Cannot generate the report: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
