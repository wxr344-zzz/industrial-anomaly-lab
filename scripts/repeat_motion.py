"""Repeat paired synthetic motion. Resample source images, never their variants."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch

from src.core import load_model, read_image, predict
from src.inspection import bottle_center, jitter_matrix, shift_matrix, warp

SEEDS = (42, 43, 44, 45, 46)
OUT = ROOT / "reports/inspection"


def main():
    torch.set_num_threads(4)
    cfg = json.loads((OUT/"profile.json").read_text())
    baseline = pd.read_csv(OUT/"geometry.csv")
    paths = sorted((ROOT/"data/bottle/test").glob("*/*.png"))
    if len(paths) != 83:
        raise ValueError("Expected the original 83 bottle images")
    nets = {n:load_model(n) for n in ("patchcore","padim")}
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for path in paths:
            dx, dy = rng.integers(-15,16,size=2)
            angle = rng.uniform(-10,10)
            source = read_image(path)
            moved = warp(source,jitter_matrix(source,dx,dy,angle))
            center = bottle_center(moved)
            aligned = moved if center is None else warp(moved,shift_matrix(moved,center,cfg["target_center"]))
            for name,(net,checkpoint,device) in nets.items():
                low = checkpoint["metadata"]["threshold"]
                if not np.isclose(low,cfg["models"][name]["low"]):
                    raise ValueError("Refresh study_geometry.py with the current weights first")
                before = predict(net,moved,device)[0]
                after = predict(net,aligned,device)[0]
                records.append(dict(seed=seed,model=name,path=path.relative_to(ROOT).as_posix(),
                    good=path.parent.name=="good",dx=int(dx),dy=int(dy),angle=angle,
                    found=center is not None,before=before,after=after,
                    before_alarm=before>low,after_alarm=after>low))
        print(f"Completed paired motion seed {seed}",flush=True)
    frame = pd.DataFrame(records)
    keys = ["model","path"]
    first = frame[frame.seed==42].set_index(keys)
    for column,mode in (("before","jitter"),("after","jitter_aligned")):
        old = baseline[baseline["mode"]==mode].set_index(keys)
        assert np.allclose(first[column],old.score.reindex(first.index),atol=1e-4)
    results = {}
    for name,g in frame.groupby("model"):
        normal = g[g.good]
        defect = g[~g.good]
        paired = normal.groupby("path")[["before_alarm","after_alarm"]].mean()
        diff = (paired.before_alarm-paired.after_alarm).to_numpy()
        bootstrap = np.random.default_rng(42).choice(diff,size=(10000,len(diff))).mean(axis=1)
        results[name] = dict(seeds=SEEDS, normal_trials=len(normal), defect_trials=len(defect),
            fp_before=int(normal.before_alarm.sum()),fp_after=int(normal.after_alarm.sum()),
            fn_before=int((~defect.before_alarm).sum()),fn_after=int((~defect.after_alarm).sum()),
            fallback=int((~g.found).sum()),fpr_drop=float(diff.mean()),
            paired_image_ci95=np.quantile(bootstrap,[.025,.975]).tolist(),
            per_seed_fp=normal.groupby("seed")[["before_alarm","after_alarm"]].sum().to_numpy().tolist(),
            per_seed_fn=defect.assign(before_fn=~defect.before_alarm,after_fn=~defect.after_alarm)
                              .groupby("seed")[["before_fn","after_fn"]].sum().to_numpy().tolist())
    frame.to_csv(OUT/"motion.tmp",index=False)
    (OUT/"motion.tmp").replace(OUT/"motion.csv")
    (OUT/"motion_summary.tmp").write_text(json.dumps(results,indent=2),encoding="utf-8")
    (OUT/"motion_summary.tmp").replace(OUT/"motion_summary.json")
    print(json.dumps(results))


if __name__=="__main__":
    main()

