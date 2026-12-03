"""Cross-check both resolutions through the application's model and sample selectors."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import read_image


def main():
    torch.set_num_threads(4)
    out = ROOT / "reports/resolution"
    rows = pd.read_csv(out / "predictions.csv")
    summary = pd.read_csv(out / "summary.csv")
    paths = {path.relative_to(ROOT).as_posix() for path in (ROOT / "data/bottle/test").glob("*/*.png")}
    assert len(paths) == 83 and len(rows) == 332
    assert len(summary) == 4 and summary.split_sha256.nunique() == 1
    sample_path = "data/bottle/test/contamination/001.png"
    check = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not check.exception and check.radio(key="resolution").value == 224
    check.selectbox(key="sample").select(ROOT / sample_path)
    verified = []
    for model in ("patchcore", "padim"):
        check.selectbox(key="model").select(model).run()
        for size in (224, 320):
            group = rows[(rows.model == model) & (rows["size"] == size)]
            assert len(group) == 83 and set(group.path) == paths
            stats = summary[(summary.model == model) & (summary["size"] == size)].iloc[0]
            defect = group.defect != "good"
            pollution = group[group.defect == "contamination"]
            assert len(pollution) == 21
            assert int((group.alarm & ~defect).sum()) == stats.fp
            assert int((~group.alarm & defect).sum()) == stats.fn
            assert pollution.peak_hit.sum() == stats.pollution_peak_hits
            assert np.isclose(pollution.pixel_ap.mean(), stats.pollution_ap)
            check.radio(key="resolution").set_value(size).run()
            assert not check.exception and not check.error, (model, size)
            assert len(check.metric) == 4
            expected = group[group.path == sample_path].iloc[0]
            assert abs(float(check.metric[1].value) - expected.score) <= 0.001, (model, size)
            assert abs(float(check.metric[2].value) - expected.threshold) <= 0.001
            assert any("人工标注" in exp.label for exp in check.expander)
            verified.append(dict(model=model, size=size, images=len(group), ui_score=check.metric[1].value))
    good_path = next((ROOT / "data/bottle/test/good").glob("*.png"))
    check.selectbox(key="sample").select(good_path).run()
    assert not check.exception and not any("人工标注" in exp.label for exp in check.expander)
    try:
        read_image(good_path, max_pixels=10)
    except ValueError:
        pass
    else:
        raise AssertionError("Image dimension limit was not enforced")
    result = dict(configurations=verified, validated_rows=len(rows), ui_sample=sample_path,
                  normal_sample_has_no_mask=True, image_dimension_guard=True)
    (out / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
