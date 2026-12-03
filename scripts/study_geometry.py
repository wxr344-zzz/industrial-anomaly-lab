"""Paired transformations, normal-only region calibration and region-weighted ROC."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_curve

from src.core import load_model, predict, read_image
from src.inspection import bottle_center, shift_matrix, triage, warp, jitter_matrix

OUT = ROOT / "reports/inspection"
GRID = (224, 224)


def aupro(heats, masks, limit=0.30):
    # Equal total positive weight per connected region; equal weight per negative pixel.
    weights = []
    for mask in masks:
        count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        sizes = np.bincount(labels.ravel(), minlength=count)
        lookup = np.ones(count)
        lookup[1:] = 1.0 / sizes[1:]
        weights.append(lookup[labels])
    x, y, _ = roc_curve(np.asarray(masks).ravel(), np.asarray(heats).ravel(),
                        sample_weight=np.asarray(weights).ravel())
    k = np.searchsorted(x, limit, side="right")
    return float(np.trapezoid(np.r_[y[:k], np.interp(limit, x, y)],
                              np.r_[x[:k], limit]) / limit)


def save_frame(rows, name):
    temp = OUT / (name + ".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(OUT / name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    split = json.loads((ROOT / "reports/split.json").read_text())
    centers = [bottle_center(read_image(ROOT / p)) for p in split["fit"]]
    target = np.median([c for c in centers if c is not None], axis=0)
    profile = {"target_center": target.tolist(), "fit_centers": sum(c is not None for c in centers),
               "grid": 224, "seed": 42, "models": {}}
    paths = sorted((ROOT / "data/bottle/test").glob("*/*.png"))
    rng = np.random.default_rng(42)
    params = [(int(rng.integers(-15, 16)), int(rng.integers(-15, 16)), float(rng.uniform(-10, 10))) for p in paths]
    rows, summaries = [], []
    for name in ("patchcore", "padim"):
        model, ckpt, device = load_model(name)
        low = ckpt["metadata"]["threshold"]
        cal = [predict(model, read_image(ROOT / p), device)[:2] for p in split["calibration"]]
        high = float(np.quantile([s for s, _ in cal], .995, method="higher"))
        pixel = float(np.quantile(np.stack([m for _, m in cal]), .995, method="higher"))
        profile["models"][name] = {"low": low, "high": high, "pixel": pixel}
        maps, masks = [], []
        for p, (dx, dy, angle) in zip(paths, params):
            base = read_image(p)
            mask = Image.new("L", base.size)
            if p.parent.name != "good":
                mp = ROOT / "data/bottle/ground_truth" / p.parent.name / (p.stem + "_mask.png")
                mask = read_image(mp).convert("L")
            trans = jitter_matrix(base, dx, dy, angle)
            pert = warp(base, trans)
            pert_mask = warp(mask, trans, mask=True)
            for mode, image, truth in (("clean",base,mask), ("clean_aligned",base,mask),
                                        ("jitter",pert,pert_mask), ("jitter_aligned",pert,pert_mask)):
                center = None
                if mode.endswith("_aligned"):
                    center = bottle_center(image)
                    if center is not None:
                        transform = shift_matrix(image, center, target)
                        image, truth = warp(image, transform), warp(truth, transform, mask=True)
                score, heat, _ = predict(model, image, device)
                gt = np.asarray(truth.resize(GRID, Image.Resampling.NEAREST)) > 0
                active = heat > pixel
                covered = np.count_nonzero(gt & active)
                if mode == "clean":
                    maps.append(heat)
                    masks.append(gt)
                rows.append(dict(model=name, mode=mode, path=p.relative_to(ROOT).as_posix(),
                                 defect=p.parent.name, dx224=dx if mode.startswith("jitter") else 0,
                                 dy224=dy if mode.startswith("jitter") else 0,
                                 angle=angle if mode.startswith("jitter") else 0,
                                 center_found=center is not None if mode.endswith("_aligned") else None,
                                 score=score, alarm=score>low, band=triage(score,low,high),
                                 coverage=covered/gt.sum() if gt.any() else None,
                                 false_area=(active & ~gt).sum()/(~gt).sum(),
                                 iou=covered/max(1,(gt | active).sum()) if gt.any() else None))
        value = aupro(maps, masks)
        frame = pd.DataFrame([r for r in rows if r["model"] == name])
        for mode, g in frame.groupby("mode", sort=False):
            good = g.defect.eq("good")
            summaries.append(dict(model=name, mode=mode, fp=int((good & g.alarm).sum()),
                                  fn=int((~good & ~g.alarm).sum()), coverage=g.coverage.mean(),
                                  false_area=g.false_area.mean(), pollution_iou=g[g.defect.eq("contamination")].iou.mean(),
                                  fallback=int(g.center_found.eq(False).sum()), aupro30=value if mode=="clean" else None))
        print(name, summaries[-4:], flush=True)
    assert len(rows) == 664
    save_frame(rows, "geometry.csv")
    save_frame(summaries, "summary.csv")
    temp = OUT / "profile.tmp"
    temp.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    temp.replace(OUT / "profile.json")


if __name__ == "__main__":
    main()

