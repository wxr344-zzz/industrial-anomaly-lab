"""Check split integrity, saved checkpoints and real UI rendering."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from src.core import load_model,predict,read_image

def main():
    torch.set_num_threads(4)
    split=json.loads((ROOT/"reports/split.json").read_text(encoding="utf-8"))
    fit=set(split["fit"]);cal=set(split["calibration"])
    assert len(fit)==167 and len(cal)==42 and not fit&cal
    assert all("/train/good/" in p for p in fit|cal)
    assert fit|cal=={p.relative_to(ROOT).as_posix() for p in (ROOT/"data/bottle/train/good").glob("*.png")}
    checks={"split_integrity":True,"checkpoint_roundtrip":{}}
    for name in ["patchcore","padim"]:
        model,ckpt,device=load_model(name)
        table=pd.read_csv(ROOT/"reports"/f"{name}_predictions.csv")
        assert len(table)==83
        score,amap,_=predict(model,read_image(ROOT/table.iloc[0]["path"]),device)
        assert np.isclose(score,table.iloc[0]["score"],rtol=1e-4,atol=1e-4),(score,table.iloc[0]["score"])
        assert amap.shape==(224,224) and np.isfinite(amap).all()
        assert np.array_equal(table.prediction.to_numpy(),(table.score>ckpt["metadata"]["threshold"]).astype(int))
        checks["checkpoint_roundtrip"][name]=True
        del model
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=90).run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.metric)==4
    checks["ui_patchcore"]={"metrics":[m.value for m in at.metric],"errors":len(at.exception)}
    at.selectbox(key="model").select("padim").run()
    assert not at.exception,[e.message for e in at.exception]
    assert len(at.metric)==4
    checks["ui_padim"]={"metrics":[m.value for m in at.metric],"errors":len(at.exception)}
    at.slider(key="threshold").set_value(1.2).run()
    assert not at.exception,[e.message for e in at.exception]
    checks["threshold_control"]=True
    (ROOT/"reports/verification.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(checks,indent=2,ensure_ascii=False))
if __name__=="__main__":main()
