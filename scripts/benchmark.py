"""Fit and evaluate one folder in MVTec layout, with no bottle-specific processing."""
import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from experiment import fit_normal
from src.core import device_name, predict, read_image


def collect(category):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", category):
        raise ValueError("Expected a category name under data/")
    folder = ROOT / "data" / category
    def images(pattern):
        return sorted(p for p in folder.glob(pattern) if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    train = images("train/good/*")
    test = images("test/*/*")
    if len(train) < 10 or {p.parent.name == "good" for p in test} != {False, True}:
        raise ValueError("Need at least 10 normal training images and test/good plus test/<defect>")
    hashes = set()
    for path in train + test:
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in hashes:
            raise ValueError(f"Byte-identical duplicate: {path}")
        hashes.add(digest)
    random.Random(42).shuffle(train)
    n = round(len(train) * 0.2)
    def names(paths):
        return sorted(p.relative_to(ROOT).as_posix() for p in paths)
    return dict(seed=42, fit=names(train[n:]), calibration=names(train[:n])), test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True)
    parser.add_argument("--device", choices=["cpu","cuda"], default=device_name())
    args = parser.parse_args()
    split, paths = collect(args.category)
    out = ROOT / "reports/benchmarks" / args.category
    out.mkdir(exist_ok=True, parents=True)
    results = []
    for name in ("patchcore","padim"):
        model, metadata, calibration = fit_normal(name, args.device, .01, split)
        threshold = metadata["threshold"]
        samples = []
        for path in paths:
            score = predict(model, read_image(path), args.device)[0]
            samples.append(dict(path=path.relative_to(ROOT).as_posix(), score=score,
                                defect=path.parent.name, alarm=score > threshold))
        frame = pd.DataFrame(samples)
        good = frame.defect.eq("good")
        summary = dict(model=name, category=args.category, threshold=threshold,
                       fit=len(split["fit"]), calibration=len(calibration),
                       normal=int(good.sum()), defects=int((~good).sum()),
                       fp=int((good & frame.alarm).sum()), fn=int((~good & ~frame.alarm).sum()),
                       auroc=float(roc_auc_score(~good,frame.score)))
        print(summary, flush=True)
        results.append(dict(summary=summary, calibration_scores=calibration, predictions=samples))
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
    payload = json.dumps(dict(split=split, results=results), indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", dir=out, encoding="utf-8", delete=False) as tmp:
        tmp.write(payload)
    Path(tmp.name).replace(out/"results.json")


if __name__ == "__main__":
    main()

