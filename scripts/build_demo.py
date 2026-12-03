"""Rebuild the offline browser explorer from the paired bottle study and local models."""
import base64
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from PIL import Image

from src.inspection import bottle_center, jitter_matrix, shift_matrix, warp
from src.core import load_model, predict, read_image, visualize

STUDY = ROOT / "reports/inspection"
DEMO = ROOT / "demo"
MODES = ("clean", "jitter", "jitter_aligned")


def preview(image):
    buf = io.BytesIO()
    image.resize((224,224), Image.Resampling.BILINEAR).save(buf, "WEBP", quality=82)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    torch.set_num_threads(4)
    cfg = json.loads((STUDY / "profile.json").read_text())
    with (STUDY / "geometry.csv").open(encoding="utf-8-sig") as stream:
        rows = {(r["model"],r["path"],r["mode"]):r for r in csv.DictReader(stream)}
    paths = sorted({p for _,p,_ in rows}, key=lambda p: ("/good/" not in p,p))
    samples = []
    models = {n:load_model(n) for n in ("patchcore","padim")}
    for path in paths:
        row = rows["patchcore",path,"jitter"]
        dx,dy,angle = [float(row[k]) for k in ("dx224","dy224","angle")]
        base = read_image(ROOT/path)
        moved = warp(base,jitter_matrix(base,dx,dy,angle))
        center = bottle_center(moved)
        aligned = moved if center is None else warp(moved,shift_matrix(moved,center,cfg["target_center"]))
        name = "/".join(path.split("/")[-2:])
        sample = dict(name=name, motion=[dx,dy,round(angle,2)], images=[])
        for mode, image in zip(MODES,(base,moved,aligned)):
            frame = {"source":preview(image)}
            for model_name,(model,checkpoint,device) in models.items():
                score, field, _ = predict(model,image,device)
                expected = float(rows[model_name,path,mode]["score"])
                if not np.isclose(score, expected, atol=0.0001):
                    raise ValueError(f"Recorded score mismatch for {path} {model_name} {mode}")
                _,overlay = visualize(image,field,checkpoint["metadata"]["heat_scale"])
                frame[model_name] = dict(score=expected, overlay=preview(overlay))
            sample["images"].append(frame)
        samples.append(sample)
    DEMO.mkdir(exist_ok=True)
    data = dict(samples=samples, models=cfg["models"])
    temp = DEMO / "data.tmp"
    temp.write_text("const study = " + json.dumps(data,ensure_ascii=True,separators=(",",":"))+";\n", encoding="utf-8")
    temp.replace(DEMO/"data.js")
    print(f"Verified {len(samples)*len(MODES)*len(models)} scores and exported {len(samples)} cases")


if __name__ == "__main__":
    main()

