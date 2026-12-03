"""Paired localization study on identical original images and a common 224px metric grid."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from experiment import fit
from src.core import device_name, load_model, predict, read_image

OUT = ROOT / "reports/resolution"
GRID = (224, 224)


def score_image(model, meta, device, path):
    image = read_image(path)
    score, heat, elapsed = predict(model, image, device, size=meta["input_size"])
    group = path.parent.name
    row = dict(path=path.relative_to(ROOT).as_posix(), defect=group, score=score,
               threshold=meta["threshold"], alarm=score > meta["threshold"], forward_ms=elapsed)
    if group == "good":
        return row

    mask_path = ROOT / "data/bottle/ground_truth" / group / f"{path.stem}_mask.png"
    with Image.open(mask_path) as im:
        mask = np.asarray(im.convert("L").resize(GRID, Image.Resampling.NEAREST)) > 0
    common_heat = np.asarray(Image.fromarray(heat).resize(GRID, Image.Resampling.BILINEAR))
    y, x = np.unravel_index(common_heat.argmax(), common_heat.shape)
    row.update(peak_x=int(x), peak_y=int(y), peak_hit=int(mask[y, x]),
               pixel_ap=average_precision_score(mask.ravel(), common_heat.ravel()))
    return row


def main():
    torch.set_num_threads(4)
    device = device_name()
    OUT.mkdir(parents=True, exist_ok=True)
    paths = sorted((ROOT / "data/bottle/test").glob("*/*.png"))
    assert len(paths) == 83
    rows, results = [], []
    for name in ("patchcore", "padim"):
        for size in (224, 320):
            if size == 320:
                fit(name, device, 0.01, size=size)
            model, ckpt, _ = load_model(name, device, size=size)
            meta = ckpt["metadata"]
            assert meta["input_size"] == size
            for _ in range(5):
                predict(model, read_image(paths[0]), device, size=size)
            trial = [dict(model=name, size=size, **score_image(model, meta, device, p)) for p in paths]
            rows.extend(trial)
            frame = pd.DataFrame(trial)
            normal = frame.defect.eq("good")
            pollution = frame[frame.defect == "contamination"]
            results.append(dict(model=name, size=size, pollution_ap=pollution.pixel_ap.mean(),
                                pollution_peak_hits=int(pollution.peak_hit.sum()),
                                pollution_n=len(pollution), all_defect_ap=frame.pixel_ap.mean(),
                                auroc=roc_auc_score(~normal, frame.score),
                                fp=int((normal & frame.alarm).sum()), fn=int((~normal & ~frame.alarm).sum()),
                                forward_median_ms=frame.forward_ms.median(), forward_p95_ms=frame.forward_ms.quantile(.95),
                                device=device, split_sha256=meta["split_sha256"]))
            print(results[-1], flush=True)
            del model, ckpt
            if device == "cuda":
                torch.cuda.empty_cache()
    assert len({r["split_sha256"] for r in results}) == 1
    for filename, records in (("predictions.csv", rows), ("summary.csv", results)):
        path = OUT / filename
        temp = path.with_suffix(".tmp")
        pd.DataFrame(records).to_csv(temp, index=False, encoding="utf-8-sig")
        temp.replace(path)


if __name__ == "__main__":
    main()

