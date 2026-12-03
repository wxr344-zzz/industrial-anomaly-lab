"""Build a portable single-file demo and an allowlisted source archive."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT/"demo"


def standalone():
    page = (DEMO/"index.html").read_text(encoding="utf-8-sig")
    css = (DEMO/"lab.css").read_text(encoding="utf-8-sig")
    page = page.replace('<link rel="stylesheet" href="lab.css">',f'<style>{css}</style>')
    for name in ["data.js","lab.js"]:
        script = (DEMO/name).read_text(encoding="utf-8-sig")
        page = page.replace(f'<script defer src="{name}"></script>',"")
        page = page.replace("</body>",f"<script>{script}</script>\n</body>")
    return page


def main():
    patterns = [
        ".github/workflows/checks.yml",".gitignore",".streamlit/config.toml","LICENSE",
        "README.md","README.zh-CN.md","app.py","start.cmd","launch.ps1","setup.ps1","train.ps1",
        "requirements*.txt","scripts/*.py","src/*.py","demo/index.html","demo/lab.css",
        "demo/lab.js","demo/data.js","demo/preview.png","reports/benchmarks/bottle/results.json",
        "reports/benchmarks/metal_nut/results.json","reports/data_audit.json","reports/split.json",
        "reports/verification.json","reports/*_metrics.json","reports/*_calibration.json",
        "reports/*_predictions.csv","reports/lighting/*.json","reports/lighting/*.csv",
        "reports/resolution/*.json","reports/resolution/*.csv","reports/resolution/README.md",
        "reports/resolution/cases.png","reports/inspection/*.csv","reports/inspection/*.json",
        "reports/inspection/demo.gif","reports/inspection/README.md","reports/inspection/latency.png"
    ]
    files=set()
    for pattern in patterns:
        matches = list(ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(pattern)
        files.update(p.relative_to(ROOT) for p in matches)
    with TemporaryDirectory(dir=ROOT) as folder:
        html = Path(folder)/"IndustrialAnomalyLab.html"
        html.write_text(standalone(),encoding="utf-8")
        archive=Path(folder)/"industrial-anomaly-lab-source.zip"
        with ZipFile(archive,"w",compression=ZIP_DEFLATED) as z:
            for name in sorted(files):
                z.write(ROOT/name,name.as_posix())
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("Source archive failed verification")
        for asset in (html,archive):
            asset.replace(ROOT/asset.name)
    print(f"Packaged {len(files)} files and standalone HTML")


if __name__=="__main__":
    main()

