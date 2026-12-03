"""Paired exposure stress test. Fixed method, images, operating points and weights."""
import sys
import json
import random
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from PIL import ImageEnhance
from src.core import build_model, device_name, load_model, predict, read_image, tensor
from src.lighting import background_level, correct_exposure

OUT = ROOT / "reports" / "lighting"
LEVELS = (0.8, 1.0, 1.2)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def evaluate(model, device, name, group, paths, threshold, reference):
    rows = []
    for path in paths:
        original = read_image(ROOT / path)
        for brightness in LEVELS:
            image = ImageEnhance.Brightness(original).enhance(brightness)
            corrected, info = correct_exposure(image, reference)
            before = predict(model, image, device)[0]
            after = before if corrected is image else predict(model, corrected, device)[0]
            rows.append(dict(model=name, group=group, path=str(path), defect=Path(path).parent.name,
                             brightness=brightness, gain=info["gain"], threshold=threshold,
                             before_score=before, after_score=after,
                             before_alarm=before > threshold, after_alarm=after > threshold))
    return rows


def refit_holdout(paths, calibration, device):
    # Same frozen ImageNet backbone. Start with a new, empty PatchCore memory bank.
    ordered = sorted(paths)
    random.Random(20261128).shuffle(ordered)
    held, fit = ordered[:40], ordered[40:]
    assert not set(held).intersection(fit + calibration)
    torch.manual_seed(42)
    model = build_model("patchcore").to(device)
    weights = torch.load(ROOT / "cache/torch/hub/checkpoints/resnet18-f37072fd.pth",
                         map_location="cpu", weights_only=True)
    keys = model.feature_extractor.feature_extractor.load_state_dict(weights, strict=False)
    assert not keys.missing_keys
    model.train()
    model.feature_extractor.eval()
    with torch.inference_mode():
        for i in range(0, len(fit), 8):
            batch = torch.stack([tensor(read_image(ROOT / p)) for p in fit[i:i + 8]])
            model(batch.to(device))
        model.subsample_embedding(sampling_ratio=0.01)
    model.eval()
    reference = median(background_level(read_image(ROOT / p)) for p in fit)
    scores = [predict(model, read_image(ROOT / p), device)[0] for p in calibration]
    threshold = float(np.quantile(scores, 0.95, method="higher"))
    write_json(OUT / "holdout_split.json", dict(fit=fit, held=held, calibration=calibration,
                                                reference=reference, threshold=threshold))
    return evaluate(model, device, "patchcore", "holdout_refit", held, threshold, reference)


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    split = json.loads((ROOT / "reports/split.json").read_text())
    ref = median(background_level(read_image(ROOT / p)) for p in split["fit"])
    test = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "data/bottle/test").glob("*/*.png"))
    assert len(test) == 83
    rows = []
    for name in ("patchcore", "padim"):
        model, checkpoint, device = load_model(name)
        threshold = checkpoint["metadata"]["threshold"]
        rows += evaluate(model, device, name, "official", test, threshold, ref)
        if name == "patchcore":
            rows += evaluate(model, device, name, "calibration", split["calibration"], threshold, ref)
        del model
        print(name, "paired evaluation finished", flush=True)
    rows += refit_holdout(split["fit"], split["calibration"], device_name())
    frame = pd.DataFrame(rows)
    normal = frame.defect.eq("good")
    for stage in ("before", "after"):
        alarm = frame[stage + "_alarm"]
        frame[stage + "_fp"] = normal & alarm
        frame[stage + "_fn"] = ~normal & ~alarm
        frame[stage + "_pollution_fn"] = frame.defect.eq("contamination") & ~alarm
    frame["new_misses"] = ~normal & frame.before_alarm & ~frame.after_alarm
    counts = ["before_fp", "after_fp", "before_fn", "after_fn", "before_pollution_fn",
              "after_pollution_fn", "new_misses"]
    summary = frame.groupby(["group", "model", "brightness"])[counts].sum().reset_index()
    for name, data in (("paired_predictions.csv", frame), ("comparison.csv", summary)):
        tmp = OUT / (name + ".tmp")
        data.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(OUT / name)
    write_json(OUT / "profile.json", dict(reference=ref, fit_count=len(split["fit"]), factors=LEVELS))
    print(summary.to_string(index=False), flush=True)

if __name__ == "__main__":
    main()

