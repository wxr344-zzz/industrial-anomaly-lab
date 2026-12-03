"""Validate paired evidence and replay actual cases in the Streamlit application."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inspection import bottle_center, regions, triage
from study_geometry import aupro

OUT = ROOT/"reports/inspection"


def main():
    data = pd.read_csv(OUT/"geometry.csv")
    old = pd.read_csv(ROOT/"reports/resolution/predictions.csv")
    profile = json.loads((OUT/"profile.json").read_text())
    assert len(data)==664 and not data.duplicated(["model","mode","path"]).any()
    assert bottle_center(Image.new("RGB",(224,224),"white")) is None
    mask=np.zeros((10,10),bool)
    mask[2:4,2:4]=True
    mask[6:9,6:9]=True
    assert np.isclose(aupro([mask.astype(float)],[mask]),1)
    assert np.isclose(aupro([np.zeros(mask.shape)],[mask]),.15)
    _, boxes, frac=regions(Image.new("RGB",(10,10)),mask.astype(float),.5)
    assert len(boxes)==2 and np.isclose(frac,.13)
    for name,grp in data.groupby("model"):
        cfg=profile["models"][name]
        assert triage(cfg["low"],cfg["low"],cfg["high"])=="OK"
        assert triage(cfg["high"],cfg["low"],cfg["high"])=="REVIEW"
        base=old[(old.model==name)&(old["size"]==224)].set_index("path")
        clean=grp[grp["mode"]=="clean"].set_index("path").reindex(base.index)
        assert np.allclose(clean.score,base.score,atol=1e-4)
        assert (grp.band==[triage(s,cfg["low"],cfg["high"]) for s in grp.score]).all()
        for _,g in grp.groupby("mode"):
            assert set(g.path)==set(base.index)
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
    def select(path):
        at.selectbox(key="sample").select(ROOT/path).run()
    def check(mode,path):
        assert not at.exception and not at.error
        row=data[(data.model=="patchcore")&(data["mode"]==mode)&(data.path==path)].iloc[0]
        assert abs(float(at.metric[1].value)-row.score)<.001
    good="data/bottle/test/good/000.png"
    select(good)
    at.checkbox(key="jitter").check().run()
    check("jitter",good)
    at.checkbox(key="align").check().run()
    check("jitter_aligned",good)
    at.checkbox(key="jitter").uncheck().run()
    at.checkbox(key="align").uncheck().run()
    p="data/bottle/test/contamination/015.png"
    select(p)
    check("clean",p)
    assert any("交并比 0.138" in t.value for t in at.markdown)
    assert any("优先复核" in t.value for t in at.markdown)
    at.radio(key="resolution").set_value(320).run()
    assert not at.exception and at.checkbox(key="align").disabled
    (OUT/"verification.json").write_text(json.dumps(dict(rows=len(data),clean_scores_match=True,
        toy_aupro_and_regions=True,ui_replay=[good,p],unvalidated_size_disabled=True),indent=2),encoding="utf-8")
    print("Inspection checks passed")


if __name__=="__main__":
    main()

